from __future__ import annotations
import os
import time
import base64
import json
import jsonlines
import traceback
from datetime import datetime
from openai import OpenAI, APIConnectionError, AuthenticationError, RateLimitError, APIError
from constant import PLATFORM, API_KEY_MAP, BASE_URL_MAP, MODEL_EXTRA_BODY_RULES


class LLM:
    """
    The language model class for generating text using different platforms.
    Features:
    - Infinite Retry with Traceback
    - Multi-Key Rotation (Load Balancing)
    - Multi-Worker Support (key_start_index)
    - Batch API Support
    - Vision API Support
    """

    def __init__(self, model_name: str, platform: PLATFORM = 'openai', api_key: str = None, key_start_index: int = 0):
        self.model_name = model_name
        self.platform = platform

        # --- 1. Key Loading Logic ---
        self.api_keys = []
        if api_key:
            # Explicitly passed key (single string or list)
            self.api_keys = [api_key] if isinstance(api_key, str) else api_key
        else:
            # Load from constant.py
            mapped_keys = API_KEY_MAP.get(platform)
            if not mapped_keys:
                # Fallback to env var
                env_key = os.environ.get(f"{platform.upper()}_API_KEY")
                if env_key: self.api_keys = [env_key]
            elif isinstance(mapped_keys, str):
                self.api_keys = [mapped_keys]
            elif isinstance(mapped_keys, list):
                self.api_keys = mapped_keys

        if not self.api_keys:
            raise ValueError(f"No API keys found for platform {platform}")

        # --- 2. Multi-Worker Load Balancing ---
        # Worker 1 gets index 0, Worker 2 gets index 1, etc.
        self.current_key_index = key_start_index % len(self.api_keys)

        self.client = self._init_client()

        self.completion_tokens = 0
        self.prompt_tokens = 0
        self.history = []
        self.batch_list = []
        self.model_token_param_map = {}
        self.model_extra_body_overrides = {}

    def _init_client(self):
        """Initialize the OpenAI client with the current key index."""
        current_key = self.api_keys[self.current_key_index]
        base_url = BASE_URL_MAP[self.platform]
        return OpenAI(api_key=current_key, base_url=base_url)

    def _rotate_key(self):
        """Rotate to the next available API key when an error occurs."""
        if len(self.api_keys) > 1:
            prev_key = self.api_keys[self.current_key_index]
            self.current_key_index = (self.current_key_index + 1) % len(self.api_keys)
            new_key = self.api_keys[self.current_key_index]
            print(
                f"\n[{datetime.now().strftime('%H:%M:%S')}] [Key Rotation] {self.platform}: ...{prev_key[-4:]} -> ...{new_key[-4:]}")
            self.client = self._init_client()
        else:
            print(
                f"\n[{datetime.now().strftime('%H:%M:%S')}] [Key Rotation] Only one key available for {self.platform}. Waiting 5 seconds before retry...")
            time.sleep(5)

    def _get_model_extra_body(self, model: str) -> dict:
        """Return provider-specific extra request fields for this model."""
        if model in self.model_extra_body_overrides:
            return self.model_extra_body_overrides[model].copy()

        model_lower = model.lower()
        for rule in MODEL_EXTRA_BODY_RULES:
            platforms = rule.get("platforms")
            if platforms and self.platform not in platforms:
                continue

            model_contains = rule.get("model_contains", [])
            if model_contains and not any(part.lower() in model_lower for part in model_contains):
                continue

            return rule.get("extra_body", {}).copy()

        return {}

    def _apply_extra_body(self, request_kwargs: dict, model: str):
        extra_body = self._get_model_extra_body(model)
        if extra_body:
            request_kwargs["extra_body"] = extra_body

    def _handle_param_compat_error(self, error: Exception, model: str) -> bool:
        """
        Adapt to provider-specific parameter requirements and retry in-place.
        Returns True when the caller should retry without rotating keys.
        """
        error_str = str(error).lower()

        if "enable_thinking" in error_str and "false" in error_str:
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] [Config Fix] Model {model} requires enable_thinking=False for non-streaming calls."
            )
            extra_body = self._get_model_extra_body(model)
            extra_body["enable_thinking"] = False
            self.model_extra_body_overrides[model] = extra_body
            return True

        if "enable_thinking" in error_str and any(
                marker in error_str for marker in ("unsupported", "unrecognized", "unknown", "invalid parameter")
        ):
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] [Config Fix] Model {model} does not support enable_thinking. Removing it."
            )
            extra_body = self._get_model_extra_body(model)
            extra_body.pop("enable_thinking", None)
            self.model_extra_body_overrides[model] = extra_body
            return True

        if "thinking" in error_str and any(
                marker in error_str for marker in ("unsupported", "unrecognized", "unknown", "invalid parameter")
        ):
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] [Config Fix] Model {model} does not support thinking.type. Removing it."
            )
            extra_body = self._get_model_extra_body(model)
            extra_body.pop("thinking", None)
            self.model_extra_body_overrides[model] = extra_body
            return True

        return False

    def generate(
            self,
            prompt: list[dict] | str,
            model: str | None = None,
            temperature: float = 0,
            max_tokens: int = 4096,
            response_format: dict = None
    ):
        """
        Generate text with infinite retry logic and full error handling.
        """
        if model is None:
            model = self.model_name

        # Prepare messages
        if isinstance(prompt, str):
            messages = [{'role': 'user', 'content': prompt}]
        else:
            messages = prompt

        # Log history
        for m in messages:
            m_copy = m.copy()
            m_copy.update({"time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())})
            self.history.append(m_copy)

        # Determine token parameter name (compatibility fix for newer models)
        token_param_name = self.model_token_param_map.get(model, 'max_completion_tokens')

        while True:  # Infinite Loop until success
            try:
                create_kwargs = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                }

                # Dynamic max tokens key
                if max_tokens and max_tokens > 0:
                    create_kwargs[token_param_name] = max_tokens

                if response_format:
                    create_kwargs["response_format"] = response_format

                self._apply_extra_body(create_kwargs, model)

                completion = self.client.chat.completions.create(**create_kwargs)

                # Usage stats (some gateways, e.g. o3-mini, omit token counts)
                if hasattr(completion, 'usage') and completion.usage:
                    self.completion_tokens += completion.usage.completion_tokens or 0
                    self.prompt_tokens += completion.usage.prompt_tokens or 0

                if hasattr(completion, 'choices') and completion.choices:
                    response = completion.choices[0].message.content
                else:
                    response = str(completion)

                if not response:
                    print(
                        f"\n[{datetime.now().strftime('%H:%M:%S')}] "
                        f"[LLM Empty Content] Model {model} returned no text. Retrying..."
                    )
                    time.sleep(1)
                    continue

                self.history.append({'role': 'assistant', 'content': response,
                                     'time': time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())})
                return response

            except (APIConnectionError, AuthenticationError, RateLimitError, APIError) as e:
                if self._handle_param_compat_error(e, model):
                    continue
                # These are usually temporary or key-related
                print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [LLM API Error] {type(e).__name__}: {e}")
                self._rotate_key()  # Switch key and retry immediately
                continue

            except Exception as e:
                # Handle specific parameter errors dynamically
                error_str = str(e).lower()
                if "'max_completion_tokens' is not supported" in error_str:
                    print(
                        f"[{datetime.now().strftime('%H:%M:%S')}] [Config Fix] Model {model} requires 'max_tokens'. Switching.")
                    self.model_token_param_map[model] = 'max_tokens'
                    token_param_name = 'max_tokens'
                    continue
                elif "'max_tokens' is not supported" in error_str:
                    print(
                        f"[{datetime.now().strftime('%H:%M:%S')}] [Config Fix] Model {model} requires 'max_completion_tokens'. Switching.")
                    self.model_token_param_map[model] = 'max_completion_tokens'
                    token_param_name = 'max_completion_tokens'
                    continue

                # For unknown errors, print full stack trace and wait
                print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [LLM Critical Error] Retrying in 2s...")
                traceback.print_exc()
                time.sleep(2)

    def get_vision_response(self, image_path: str, prompt: str, model: str = None, max_tokens: int = 4096):
        """
        Generate text based on image with infinite retry.
        """

        def encode_image(image_path):
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode("utf-8")

        if model is None:
            model = self.model_name

        base64_image = encode_image(image_path)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        token_param_name = self.model_token_param_map.get(model, 'max_completion_tokens')
        if not max_tokens or max_tokens <= 0:
            max_tokens = 4096

        while True:
            try:
                create_kwargs = {
                    "model": model,
                    "messages": messages,
                }
                create_kwargs[token_param_name] = max_tokens

                self._apply_extra_body(create_kwargs, model)

                completion = self.client.chat.completions.create(**create_kwargs)

                if hasattr(completion, 'usage') and completion.usage:
                    self.completion_tokens += completion.usage.completion_tokens or 0
                    self.prompt_tokens += completion.usage.prompt_tokens or 0

                response = completion.choices[0].message.content
                self.history.append({'role': 'assistant', 'content': response,
                                     'time': time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())})
                return response

            except (APIConnectionError, AuthenticationError, RateLimitError, APIError) as e:
                print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [Vision API Error] {type(e).__name__}: {e}")
                self._rotate_key()
                continue

            except Exception as e:
                # Param compatibility check
                error_str = str(e).lower()
                if "'max_completion_tokens' is not supported" in error_str:
                    self.model_token_param_map[model] = 'max_tokens'
                    token_param_name = 'max_tokens'
                    continue
                elif "'max_tokens' is not supported" in error_str:
                    self.model_token_param_map[model] = 'max_completion_tokens'
                    token_param_name = 'max_completion_tokens'
                    continue

                print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [Vision Critical Error] Retrying...")
                traceback.print_exc()
                time.sleep(5)

    # --- Batch API Support ---

    def add_batch_item(
            self,
            custom_id: str,
            prompt: list[dict] | str,
            image_path: str = None,
            model: str = None,
            end_point: str = '/v1/chat/completions',
            max_tokens: int = 1024,
            temperature: float = 0
    ):
        """
        Construct a batch request item and add it to the list.
        """
        assert len(self.batch_list) < 50000, "The batch list is full."
        if model is None:
            model = self.model_name

        system_prompt = []
        user_prompt = []
        image_prompt = []

        if isinstance(prompt, str):
            user_prompt.append(prompt)
        else:
            for p in prompt:
                if p['role'] == 'user':
                    user_prompt.append({"type": "text", "text": p['content']})
                else:
                    system_prompt.append({"type": "text", "text": p['content']})

        if image_path is not None:
            with open(image_path, "rb") as image_file:
                base64_image = base64.b64encode(image_file.read()).decode("utf-8")
            image_prompt = [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}",
                    },
                }
            ]

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        content_payload = [*image_prompt, *user_prompt] if image_prompt else user_prompt
        messages.append({"role": "user", "content": content_payload})

        token_param_name = self.model_token_param_map.get(model, 'max_completion_tokens')
        effective_max_tokens = max_tokens if max_tokens and max_tokens > 0 else 1024

        body_dict = {
            "model": model,
            "messages": messages,
            token_param_name: effective_max_tokens,
            "temperature": temperature
        }

        self.batch_list.append(
            {
                "custom_id": custom_id,
                "method": "POST",
                "url": end_point,
                "body": body_dict
            }
        )
        return len(self.batch_list)

    def generate_batch(self, batch_list: list[dict] = None, description: str = "nightly eval job"):
        """
        Upload batch file and create batch job.
        """
        if batch_list is not None:
            self.batch_list = batch_list

        with jsonlines.open('batch_list.jsonl', 'w') as writer:
            for item in self.batch_list:
                writer.write(item)

        # Retry logic for batch creation
        while True:
            try:
                # 1. Upload File
                batch_input_file = self.client.files.create(
                    file=open("batch_list.jsonl", "rb"),
                    purpose="batch"
                )
                print(f"[Batch] File Uploaded: {batch_input_file.id}")

                # 2. Create Job
                batch = self.client.batches.create(
                    input_file_id=batch_input_file.id,
                    endpoint="/v1/chat/completions",
                    completion_window="24h",
                    metadata={
                        "description": description
                    }
                )
                print(f"[Batch] Job Created: {batch.id}")

                # 3. Save Metadata
                try:
                    with open(f'{batch.id}_metadata.json', 'w') as f:
                        json.dump(batch.model_dump(), f)
                except Exception as e:
                    print(f"Warning: Could not save Pydantic model dump: {e}. Saving string repr.")
                    with open(f'{batch.id}_metadata.txt', 'w') as f:
                        f.write(str(batch))

                return batch

            except Exception as e:
                print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [Batch Creation Error] {e}. Retrying in 5s...")
                time.sleep(5)

    def list_batches(self):
        batches = self.client.batches.list()
        print(batches)
        return batches

    def get_batch_result(self, batch_id: str):
        """
        Retrieve batch status, and download output/error files if complete.
        """
        batch = self.client.batches.retrieve(batch_id)

        status_desc = {
            "validating": "Input file is being validated",
            "failed": "Input file failed validation",
            "in_progress": "Batch is running",
            "finalizing": "Results are being prepared",
            "completed": "Batch completed",
            "expired": "Batch expired",
            "cancelling": "Batch cancelling",
            "cancelled": "Batch cancelled"
        }

        print(f"Batch Status: {batch.status} ({status_desc.get(batch.status, 'Unknown')})")

        if batch.status in ["completed", "expired"]:
            # Download Output
            if hasattr(batch, 'output_file_id') and batch.output_file_id:
                try:
                    print(f"Downloading Output File: {batch.output_file_id}")
                    output_file_response = self.client.files.content(batch.output_file_id)
                    filename = f'{batch.id}_result.jsonl'
                    with open(filename, 'w') as f:
                        f.write(output_file_response.text)
                    print(f"Saved to {filename}")
                except Exception as e:
                    print(f"Error saving output file: {e}")
            else:
                print("No output file ID found.")

            # Download Errors
            if hasattr(batch, 'error_file_id') and batch.error_file_id:
                try:
                    print(f"Downloading Error File: {batch.error_file_id}")
                    error_file_response = self.client.files.content(batch.error_file_id)
                    filename = f'{batch.id}_error.jsonl'
                    with open(filename, 'w') as f:
                        f.write(error_file_response.text)
                    print(f"Saved to {filename}")
                except Exception as e:
                    print(f"Error saving error file: {e}")
            else:
                print("No error file ID found.")

        return batch

    def cancel_batch(self, batch_id: str):
        batch = self.client.batches.cancel(batch_id)
        print(f"Batch {batch_id} cancelled.")
        return batch

    def clear_history(self):
        """
        Clear the history of generated text.
        """
        self.history = []

    def save_history(self, path: str):
        """
        Save the history of generated text to a file.
        Args:
            path (str): The path to save the history.
        """
        with jsonlines.open(path, 'w') as writer:
            for item in self.history:
                writer.write(item)

    def __repr__(self):
        return f"LLM(model_name={self.model_name}, platform={self.platform})"