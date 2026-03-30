import os

from dataclasses_json.stringcase import spinalcase
from langchain_openai import ChatOpenAI

os.environ["OPENAI_API_KEY"]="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"
os.environ["HF_TOKEN"] = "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"

from dataclasses import FrozenInstanceError

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import (ChatHuggingFace, HuggingFaceEmbeddings,
                                   HuggingFaceEndpoint)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api import (NoTranscriptFound, TranscriptsDisabled,
                                    VideoUnavailable, YouTubeTranscriptApi)

'step 1 A indexing Document loading '

video_id = "bMZBLfDriHI"

try :
    api = YouTubeTranscriptApi()
    transcript_list = api.fetch(video_id, languages=['en'])
    'transcript = " ".join(item["text"] for item in transcript_list)'
    transcript = " ".join(item.text for item in transcript_list)
    print(transcript)

except TranscriptsDisabled:
    print("Transcripts are disabled for this video.")

'step 1 B indexing TEXT SPLITTING'


splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = splitter.create_documents([transcript])
#chunks = splitter.split_text(transcript)
print(len(chunks))

'step 1c 1d embedding generation and storing in vector stores'
#embedding = OpenAIEmbeddings(model="text-embedding-3-small" )
embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2") #Hugging face is a Embedding model
vector_store = FAISS.from_documents(chunks, embedding) #FAISS is a vector store
print(vector_store.index_to_docstore_id)
first_id =vector_store.index_to_docstore_id[0] #we cannot use the UUIDs because the FAISS generates new id each time
print(vector_store.get_by_ids([first_id]))

"STEP 2 RETRIVAL input= querry output =list of doc"

retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":4})
print(retriever)
print()
print()

print(retriever.invoke("who is Vijay"))

"step 3 Augmented"

#llm = ChatOpenAI(model="gpt-4o-mini",temperature=0.2)

llm_endpoint = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.3",
    task="conversational",
    huggingfacehub_api_token="hf_your_token_here",
    max_new_tokens=512
)
llm = ChatHuggingFace(llm=llm_endpoint)

prompt = PromptTemplate(
    template="""
    you are a helpful assistant .
    Answer the question only fro the provided transcription context.
    if the context is insufficient, just say you don't know
    
    {context}
    Question: {question}
    """,
    input_variables=[ 'context', 'question']
    )
question ="is the topic DMK discussed in this video? if yes then what was it"
docs = (retriever.invoke(question))
print(docs)
context_text = "\n\n".join(doc.page_content for doc in docs)
print(context_text)

final_prompt = prompt.invoke({"context":context_text,"question":question})
print(final_prompt)

answer = llm.invoke(final_prompt)
print(answer)