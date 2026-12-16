import os
from abc import ABC, abstractmethod
import ast
from datetime import datetime
import json

class LLMRunner(ABC):
    @abstractmethod
    def pre_train(self):
        pass

    @abstractmethod
    def train(self):
        pass

    # Saves the model to file after training. File name is to be specified in config
    @abstractmethod
    def save(self):
        pass

    # Loads trained model to make predictions
    @abstractmethod
    def load_model(self, model_filename):
        pass

    @abstractmethod
    def predict(self, model_path):
        pass

    def __init__(self, runner_config):
        self.runner_config = runner_config
        self.root_dir = runner_config['training_input']
        self.raw_input_dir = runner_config['raw_input']
        self.models_dir = runner_config['models']
        self.output_json_dir = runner_config['output_json_dir']

        self.classes = ast.literal_eval(runner_config['training_categories'])

    def get_output_json_filename(self):
        predict_from_model_name = self.runner_config.get("predict_from_model_file", 'undefined_model.pth')
        current_time = datetime.now().strftime("%H.%M.%S")
        return f"{current_time}_{predict_from_model_name}.json"

    def save_results(self, results):
        output_json_filename = self.get_output_json_filename()
        print(f"Writing results to {output_json_filename}")

        output_dir = os.path.abspath(self.output_json_dir)
        os.makedirs(output_dir, exist_ok=True)
        output_json_file = os.path.join(output_dir, output_json_filename)  # self.output_json

        with open(output_json_file, 'w') as f:
            json.dump(results, f, indent=4)
        print(f"Results saved to {output_json_file}")
