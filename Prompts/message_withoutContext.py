from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

model = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-Coder-480B-A35B-Instruct",
    max_new_tokens=512,
    do_sample=True
)

chat = ChatHuggingFace(llm=model, verbose=True)

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Chat ended.")
        break
    
    # Only send the current input, no previous messages
    messages = [("system", "You are a helpful assistant."),
                ("human", user_input)]
    
    with open("message_withoutContext.txt", "a") as f:
        f.write(f"\nUser: {user_input}\n")
    result = chat.invoke(messages)
    with open("message_withoutContext.txt", "a") as f:
        f.write(f"Bot: {result.content}\n")
    print(f"Bot: {result.content}")