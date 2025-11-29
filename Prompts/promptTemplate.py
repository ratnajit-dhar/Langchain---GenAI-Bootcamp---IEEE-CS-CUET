from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

model = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-Coder-480B-A35B-Instruct",
    max_new_tokens=512,
    do_sample=False
)

chat = ChatHuggingFace(llm=model, verbose=True)

template = "Translate the following sentence to {language}: {text}"
prompt = PromptTemplate(
    input_variables=["text", "language"],
    template=template
)

user_input = "CUET is called Green Heaven"
target_language = "German"
filled_prompt = prompt.format(text=user_input, language=target_language)
 
messages = [
    ("system", "You are a helpful translator."),
    ("human", filled_prompt)
]

result = chat.invoke(messages)
with open("promptTemplate.txt", "a") as f:
    f.write("\n")
    f.write(result.content)
# print(result.content)
