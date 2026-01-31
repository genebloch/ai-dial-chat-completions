from aidial_client import Dial, AsyncDial

from task.clients.base import BaseClient
from task.constants import DIAL_ENDPOINT
from task.models.message import Message
from task.models.role import Role


class DialClient(BaseClient):
    _client: Dial
    _async_client: AsyncDial

    def __init__(self, deployment_name: str):
        super().__init__(deployment_name)
        # Initialize SDK clients
        # Documentation: https://pypi.org/project/aidial-client/
        # 1. Create Dial client with base_url and api_key
        self._client = Dial(base_url=DIAL_ENDPOINT, api_key=self._api_key)
        # 2. Create AsyncDial client with base_url and api_key
        self._async_client = AsyncDial(base_url=DIAL_ENDPOINT, api_key=self._api_key)

    def get_completion(self, messages: list[Message]) -> Message:
        # 1. Create chat completions request
        response = self._client.chat.completions.create(
            deployment_name=self._deployment_name,
            messages=[msg.to_dict() for msg in messages],
        )

        # 2. Check choices and extract content
        choices = getattr(response, "choices", None)
        if choices is None and isinstance(response, dict):
            choices = response.get("choices")
        if choices and len(choices) > 0:
            first = choices[0]
            message_obj = getattr(first, "message", None)
            if message_obj is None and isinstance(first, dict):
                message_obj = first.get("message")
            content = None
            if message_obj is not None:
                content = getattr(message_obj, "content", None)
                if content is None and isinstance(message_obj, dict):
                    content = message_obj.get("content")
            if content:
                print(content)
                return Message(role=Role.AI, content=content)

        # 3. No choices found
        raise Exception("No choices in response found")

    async def stream_completion(self, messages: list[Message]) -> Message:
        # 1. Create streaming chat completions request
        chunks = await self._async_client.chat.completions.create(
            deployment_name=self._deployment_name,
            messages=[msg.to_dict() for msg in messages],
            stream=True,
        )

        # 2. Collect content chunks
        contents: list[str] = []

        # 3. Iterate async chunks
        async for chunk in chunks:
            # 4. Extract delta content if present
            choices = getattr(chunk, "choices", None)
            if choices is None and isinstance(chunk, dict):
                choices = chunk.get("choices")
            if choices and len(choices) > 0:
                first = choices[0]
                delta = getattr(first, "delta", None)
                if delta is None and isinstance(first, dict):
                    delta = first.get("delta")
                content = None
                if delta is not None:
                    content = getattr(delta, "content", None)
                    if content is None and isinstance(delta, dict):
                        content = delta.get("content")
                if content:
                    print(content, end='')
                    contents.append(content)

        # 5. End of streaming line break
        print()
        # 6. Return assistant message with combined content
        return Message(role=Role.AI, content=''.join(contents))
