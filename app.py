import streamlit as st
from transformers import BertTokenizer, BertModel
import torch
from sklearn.metrics.pairwise import cosine_similarity
import base64


def set_background(image_path):
    with open(image_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode()
    css = f"""
    <style>
    .stApp {{
        background-image: url("data:image/png;base64,{encoded_string}");
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

set_background(r"/home/sachin/Downloads/Geming_genrated_photo/g.png")

@st.cache_resource
def load_bert_model():
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertModel.from_pretrained('bert-base-uncased')
    return tokenizer, model

tokenizer, model = load_bert_model()

qa_pairs = {
    "What is your name?": "I am a chatbot powered by BERT!",
    "How are you?": "I'm just a bunch of code, but I'm doing great!",
    "What is BERT?": "BERT stands for Bidirectional Encoder Representations from Transformers. It’s a powerful NLP model.",
    "Tell me a joke.": "Why don't programmers like nature? It has too many bugs.",
    "what is data science": "Data Science is the study of analyzing data to find useful information. It uses tools like math, statistics, and programming to understand patterns and make predictions. Data scientists work with large amounts of data to solve real-world problems. It's about turning data into smart decisions.",
    "what is your use":"A BERT-based chatbot uses the BERT model to understand and respond to user queries by analyzing the context of the conversation. It can handle tasks like answering questions, providing information, or engaging in dialogue by comparing user inputs with predefined responses or generating replies. BERT's deep understanding of language helps the chatbot give more accurate and context-aware answers.",
    "What is ai":"Artificial Intelligence (AI) is the ability of machines to simulate human intelligence. It enables systems to learn from data, make decisions, and perform tasks like understanding language, recognizing images, or solving problems. AI aims to make machines think and act intelligently.",
    "what is microsoft azure":"Microsoft Azure is a cloud computing platform and service provided by Microsoft. It offers tools and resources for building, deploying, and managing applications and services through Microsoft's global data centers. Azure supports a wide range of services like virtual machines, databases, AI, analytics, and storage, making it a flexible solution for businesses and developers.",
    "What is your name?": "I am a chatbot powered by BERT!",
    "How are you?": "I'm just a bunch of code, but I'm doing great!",
    "What is BERT?": "BERT stands for Bidirectional Encoder Representations from Transformers. It’s a powerful NLP model.",
    "Tell me a joke.": "Why don't programmers like nature? It has too many bugs.",
    "what is data science": "Data Science is the study of analyzing data to find useful information. It uses tools like math, statistics, and programming to understand patterns and make predictions. Data scientists work with large amounts of data to solve real-world problems. It's about turning data into smart decisions.",
    "what is your use":"A BERT-based chatbot uses the BERT model to understand and respond to user queries by analyzing the context of the conversation. It can handle tasks like answering questions, providing information, or engaging in dialogue by comparing user inputs with predefined responses or generating replies. BERT's deep understanding of language helps the chatbot give more accurate and context-aware answers.",
    "What is ai":"Artificial Intelligence (AI) is the ability of machines to simulate human intelligence. It enables systems to learn from data, make decisions, and perform tasks like understanding language, recognizing images, or solving problems. AI aims to make machines think and act intelligently.",
    "what is microsoft azure":"Microsoft Azure is a cloud computing platform and service provided by Microsoft. It offers tools and resources for building, deploying, and managing applications and services through Microsoft's global data centers. Azure supports a wide range of services like virtual machines, databases, AI, analytics, and storage, making it a flexible solution for businesses and developers.",
    "Who is Sachin Naiknaware" : "Sachin Laxman Naiknaware is a Data Engineer and AI/ML professional from Dharashiv, Maharashtra, India.",
    "What is machine learning?": "Machine Learning is a subset of AI that allows systems to learn patterns from data and improve performance without being explicitly programmed.",
    "Explain deep learning": "Deep Learning is a branch of machine learning that uses neural networks with many layers to model complex patterns in data, often used in image recognition, NLP, and speech processing.",
    "What is Python?": "Python is a high-level programming language known for its simplicity and versatility. It’s widely used in data science, AI, web development, and automation.",
    "What is cloud computing?": "Cloud computing is the delivery of computing services like servers, storage, databases, networking, software, and analytics over the internet, enabling scalability and flexibility.",
    "What is NLP?": "Natural Language Processing (NLP) is a field of AI that focuses on enabling machines to understand, interpret, and generate human language.",
    "What is SQL?": "SQL stands for Structured Query Language. It is used to manage and query relational databases.",
    "What is PyTorch?": "PyTorch is an open-source deep learning framework developed by Facebook. It is widely used for building and training neural networks.",
    "What is TensorFlow?": "TensorFlow is an open-source machine learning framework developed by Google, used for building and deploying ML models.",
    "What is Generative AI?": "Generative AI refers to AI systems that can create new content such as text, images, music, or code, often using models like GANs or transformers.",
    "What is Docker?": "Docker is a platform that allows developers to package applications into containers, ensuring consistency across different environments.",
    "What is GitHub?": "GitHub is a platform for version control and collaboration, allowing developers to host and review code, manage projects, and work together."
}

def get_bert_embedding(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).numpy()

predefined_embeddings = {question: get_bert_embedding(question) for question in qa_pairs}

def chatbot_response(user_input):
    user_embedding = get_bert_embedding(user_input)
   
    similarities = {
        question: cosine_similarity(user_embedding, predefined_embeddings[question])[0][0]
        for question in qa_pairs
    }
   
    best_match = max(similarities, key=similarities.get)
   
    if similarities[best_match] > 0.5:  
        return qa_pairs[best_match]
    else:
        return "I'm not sure how to respond to that."

st.title("BERT Chatbot")
st.write("This is a BERT-powered chatbot application with a simple user interface built using Streamlit. It allows users to type queries and receive responses based on a predefined set of questions and answers.")
st.subheader("Ask me anything!")

user_input = st.text_input("You:", placeholder="Type your message here...")

if user_input:
    response = chatbot_response(user_input)
    st.write(f"**Chatbot:** {response}")

st.markdown("---")
