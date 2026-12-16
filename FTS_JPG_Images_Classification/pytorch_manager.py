import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from rgb_dataset import RgbDataset
from fts_dataset import FtsDataset

from llm_runner import LLMRunner

class PyTorchManager(LLMRunner):
    class ColorCNN(nn.Module):
        def __init__(self):
            super(PyTorchManager.ColorCNN, self).__init__()
            self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
            self.pool = nn.MaxPool2d(2, 2)
            self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
            self.fc1 = nn.Linear(32 * 64 * 64, 128)
            self.fc2 = nn.Linear(128, 3)

        def forward(self, x):
            x = self.pool(torch.relu(self.conv1(x)))
            x = self.pool(torch.relu(self.conv2(x)))
            x = x.view(-1, 32 * 64 * 64)
            x = torch.relu(self.fc1(x))
            x = self.fc2(x)
            return x

    def __init__(self, config):
        super().__init__(config)

        if self.runner_config["data_type"] == "jpg":
            print("init PyTorchManager for JPG")
            self.transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
            ])
        elif self.runner_config["data_type"] == "fts":
            print("init PyTorchManager for FTS")
            self.transform = transforms.Compose([
                transforms.Resize((256, 256)),
            ])
        else:
            raise NotImplementedError(f"unimplemented data type: {self.runner_config['data_type']}")

        self.dataset = None
        self.dataloader = None
        self.model = None
        self.criterion = None
        self.optimizer = None

    def create_dataset(self, is_training):
        data_type = self.runner_config.get("data_type", "jpg").lower()

        if data_type == "jpg":
            dataset_class = RgbDataset

        elif data_type == "fts":
            dataset_class = FtsDataset

        else:
            raise ValueError(f"Unsupported data type: {data_type}")

        return dataset_class(
            root_dir=self.root_dir if is_training else self.raw_input_dir,
            transform=self.transform,
            is_training=is_training,
            training_classes=self.classes
        )

    def load_dataset(self):
        self.dataset = self.create_dataset(is_training=True)
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=32,
            shuffle=True
        )


    def initialize_model(self):
        self.model = self.ColorCNN()
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

    def pre_train(self):
        self.load_dataset()
        self.initialize_model()

    def train(self):
        epochs = int(self.runner_config.get('epochs', 10))
        if not self.dataloader or not self.model or not self.optimizer:
            raise ValueError("Dataset, model, or optimizer not initialized. Call load_dataset() and initialize_model() first.")

        for epoch in range(epochs):
            for i, (images, labels) in enumerate(self.dataloader):
                self.optimizer.zero_grad()
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
                if i % 10 == 0:
                    print(f'Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(self.dataloader)}], Loss: {loss.item():.4f}')
        print("Training complete!")
        self.save()

    def save(self):
        model_filename = self.runner_config.get("model_file", 'model.pth')
        model_path = os.path.join(self.models_dir, model_filename)
        torch.save(self.model.state_dict(), model_path)
        print(f"Model saved to {model_path}")


    def load_model(self, model_filename):
        model_path = os.path.join(self.models_dir, model_filename)
        self.model = self.ColorCNN()
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()
        print(f"Model loaded from {model_path}")

    def predict(self):
        dataset = self.create_dataset(is_training=False)
        results = {}

        with torch.no_grad():
            for image, img_path in dataset:
                image = image.unsqueeze(0)
                outputs = self.model(image)

                # Calculate probabilities for all categories
                probabilities = torch.softmax(outputs, dim=1)[0]

                # Find the category with the highest probability
                predicted_idx = torch.argmax(probabilities).item()
                predicted_category = self.classes[predicted_idx]

                # Build the result for this image
                results[os.path.basename(img_path)] = {
                    "predicted_category": predicted_category,
                    "probabilities": {
                        category: round(probabilities[i].item(), 6)
                        for i, category in enumerate(self.classes)
                    }
                }

        self.save_results(results)
        return results

