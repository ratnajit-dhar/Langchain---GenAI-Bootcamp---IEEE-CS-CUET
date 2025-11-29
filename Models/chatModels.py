from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

model = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-Coder-480B-A35B-Instruct",
    max_new_tokens=512,
    do_sample=False,
    repetition_penalty=1.03,
)

chat = ChatHuggingFace(llm=model, verbose=True)

messages = [
    ("system", "You are a helpful translator. Translate the user sentence to French."),
    ("human", "CUET is called Green Heaven"),
]

result = chat.invoke(messages)
with open("chatModels.txt", "w") as f:
    f.write(result.content)
# print(result.content)