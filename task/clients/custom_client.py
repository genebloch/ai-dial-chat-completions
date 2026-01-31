import json
import aiohttp
import requests

from task.clients.base import BaseClient
from task.constants import DIAL_ENDPOINT
from task.models.message import Message
from task.models.role import Role


class DialClient(BaseClient):
    _endpoint: str
    _api_key: str

    def __init__(self, deployment_name: str):
        super().__init__(deployment_name)
        self._endpoint = DIAL_ENDPOINT + f"/openai/deployments/{deployment_name}/chat/completions"

    def get_completion(self, messages: list[Message]) -> Message:
        """
        Send synchronous request to DIAL API and return AI response.
        """
        # 1. Headers
        headers = {
            "api-key": self._api_key,
            "Content-Type": "application/json",
        }
        # 2. Request body
        request_data = {
            "messages": [msg.to_dict() for msg in messages],
        }
        # Optional: print request for debugging
        print("[CustomDialClient] Request:")
        print(json.dumps(request_data, indent=2))

        # 3. POST request
        response = requests.post(self._endpoint, headers=headers, json=request_data)

        # 4. Handle response
        if response.status_code == 200:
            data = response.json()
            choices = data.get("choices")
            if choices and len(choices) > 0:
                message = choices[0].get("message", {})
                content = message.get("content")
                if content:
                    print(content)
                    return Message(role=Role.AI, content=content)
            raise ValueError("No Choice has been present in the response")
        # 5. Non-200
        raise Exception(f"HTTP {response.status_code}: {response.text}")

    async def stream_completion(self, messages: list[Message]) -> Message:
        """
        Send asynchronous streaming request to DIAL API and return AI response.
        """
        # 1. Headers
        headers = {
            "api-key": self._api_key,
            "Content-Type": "application/json",
        }
        # 2. Request body with streaming enabled
        request_data = {
            "stream": True,
            "messages": [msg.to_dict() for msg in messages],
        }
        print("[CustomDialClient] Streaming Request:")
        print(json.dumps(request_data, indent=2))

        # 3. Contents accumulator
        contents: list[str] = []

        # 4. Session
        async with aiohttp.ClientSession() as session:
            # 5. POST streaming request
            async with session.post(self._endpoint, json=request_data, headers=headers) as resp:
                # 6. Handle streaming response
                if resp.status == 200:
                    async for line in resp.content:
                        line_str = line.decode('utf-8').strip()
                        if line_str.startswith("data: "):
                            data = line_str[6:].strip()
                            if data != "[DONE]":
                                snippet = self._get_content_snippet(data)
                                if snippet:
                                    print(snippet, end='')
                                    contents.append(snippet)
                            else:
                                # End of stream marker
                                print()
                else:
                    error_text = await resp.text()
                    print(f"{resp.status} {error_text}")

        # 7. Return combined assistant message
        return Message(role=Role.AI, content=''.join(contents))

    def _get_content_snippet(self, data: str) -> str:
        """
        Extract content from streaming data chunk.
        """
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            return ""
        choices = payload.get("choices")
        if choices and len(choices) > 0:
            delta = choices[0].get("delta", {})
            return delta.get("content", "")
        return ""
