import asyncio

from task.clients.client import DialClient
from task.clients.custom_client import DialClient as CustomDialClient
from task.constants import DEFAULT_SYSTEM_PROMPT
from task.models.conversation import Conversation
from task.models.message import Message
from task.models.role import Role


async def start(stream: bool) -> None:
    # 1.1/1.2: Choose deployment and client type
    deployment_name = input("Enter deployment name (default 'gpt-4o'): ").strip() or "gpt-4o"
    use_custom = input("Use CustomDialClient? (y/N): ").strip().lower() in ("y", "yes")
    client = CustomDialClient(deployment_name) if use_custom else DialClient(deployment_name)

    # 2: Create Conversation
    conversation = Conversation()

    # 3: System prompt (input or default)
    system_prompt = input("System prompt (blank for default): ").strip() or DEFAULT_SYSTEM_PROMPT
    conversation.add_message(Message(role=Role.SYSTEM, content=system_prompt))

    # 4-8: Chat loop
    while True:
        user_text = input("You: ").strip()
        # 5: Exit on 'exit'
        if user_text.lower() == "exit":
            print("Exiting chat...")
            break

        # 6: Add user message
        conversation.add_message(Message(role=Role.USER, content=user_text))

        # 7: Choose streaming vs regular completion
        if stream:
            assistant_msg = await client.stream_completion(conversation.get_messages())
        else:
            assistant_msg = client.get_completion(conversation.get_messages())

        # 8: Add assistant message
        conversation.add_message(assistant_msg)


asyncio.run(
    start(True)
)
