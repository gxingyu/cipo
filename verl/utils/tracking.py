# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Console-only metrics for local runs."""
from verl.utils.logger.aggregate_logger import LocalLogger


class Tracking:
    def __init__(self, project_name, experiment_name, default_backend="console", config=None):
        if default_backend != "console" and list(default_backend) != ["console"]:
            raise ValueError("Use the console logger")
        self.logger = LocalLogger(print_to_console=True)

    def log(self, data, step, backend=None):
        if backend is None or "console" in backend:
            self.logger.log(data=data, step=step)


class ValidationGenerationsLogger:
    def log(self, loggers, samples, step):
        if "console" in loggers:
            for sample in samples:
                print(step, sample)
