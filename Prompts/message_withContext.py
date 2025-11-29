from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

model = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-Coder-480B-A35B-Instruct",
    max_new_tokens=512,
    do_sample=True
)

chat = ChatHuggingFace(llm=model, verbose=True)

messages = [
    ("system", "You are a helpful assistant.")
]

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Chat ended.")
        break

    messages.append(("human", user_input))
    with open("message_withContext.txt", "a") as f:
        f.write(f"\nUser: {user_input}\n")
    result = chat.invoke(messages)
    with open("message_withContext.txt", "a") as f:
        f.write(f"Bot: {result.content}\n")
    messages.append(("ai", result.content))
    print(f"Bot: {result.content}")
