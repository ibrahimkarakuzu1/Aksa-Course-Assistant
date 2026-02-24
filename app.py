import streamlit as st
import os
import torch

from langchain_community.chat_models import ChatOllama
from langchain.chains import RetrievalQA
from langchain.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.llms import Ollama




#Sayfa Ayarları
st.set_page_config(page_title="Aksa Dersleri Asistanı", layout="wide")

# --- Sabit Ayarlar ---
PERSIST_DIRECTORY = "./chroma_db"  # Veritabanının kaydedileceği yer
SOURCE_DIRECTORY = "./data"     # PDF'lerin olduğu klasör
MODEL_NAME = "llama3.1"            # Ollama'daki modelin adı

# --- Arayüz: Başlık ve Durum Paneli ---
st.title("📚 Aksa Dersleri - AI Asistanı")
# --- Yan Menü (Sidebar) ---
with st.sidebar:
    st.header("⚙️ Kontrol Paneli")
    
    st.info(f"📂 Kaynak Klasör: `{SOURCE_DIRECTORY}`")
    
    if st.button("Veritabanını Oluştur / Güncelle"):
        with st.spinner(f"PDF'ler okunuyor, vektörleniyor..."):
            try:
                # 1. Klasörden Yükleme
                if not os.path.exists(SOURCE_DIRECTORY):
                    os.makedirs(SOURCE_DIRECTORY)
                    st.error(f"'{SOURCE_DIRECTORY}' klasörü bulunamadı")
                else:
                    loader = PyPDFDirectoryLoader(SOURCE_DIRECTORY)
                    data = loader.load()
                    
                    if len(data) == 0:
                        st.warning("Klasör boş Lütfen 'data' klasörüne PDF dosyalarını atın.")
                    else:
                        # 2. Parçalama (Chunking)
                        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
                        all_splits = text_splitter.split_documents(data)
                        
                        # 3. Vektörleştirme 
                        device_target = 'cuda' if torch.cuda.is_available() else 'cpu'
                        
                        embedding_model = HuggingFaceEmbeddings(
                            model_name="sentence-transformers/all-MiniLM-L6-v2",
                            model_kwargs={'device': device_target} 
                        )
                        
                        # 4. Veritabanına Kayıt
                        # Eski veritabanı varsa üzerine yazar veya günceller
                        vectorstore = Chroma.from_documents(
                            documents=all_splits,
                            embedding=embedding_model,
                            persist_directory=PERSIST_DIRECTORY
                        )
                        
                        st.success(f"✅ Başarılı! {len(data)} belge tarandı, {len(all_splits)} parçaya bölündü ve hafızaya alındı.")
            
            except Exception as e:
                st.error(f"Bir hata oluştu: {e}")

# --- Ana Sohbet Mantığı ---

# Session State 
if "messages" not in st.session_state:
    st.session_state.messages = []

# Mesajları Ekrana Yazdır
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Kullanıcı Girdisi
if prompt := st.chat_input("Dersler hakkında bir soru sorun..."):
    # Kullanıcı mesajını ekle
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Cevap Üretimi
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        # Veritabanı var mı kontrol et
        if not os.path.exists(PERSIST_DIRECTORY) or not os.listdir(PERSIST_DIRECTORY):
            st.warning("⚠️ Veritabanı bulunamadı. Lütfen sol menüden 'Veritabanını Oluştur' butonuna basın.")
        else:
            try:
                # Vektör DB'yi Diskten Yükle
                device_target = 'cuda' if torch.cuda.is_available() else 'cpu'
                
                embedding_model = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_kwargs={'device': device_target}
                )
                
                vectorstore = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embedding_model)
                
                # LLM Bağlantısı (Ollama)
                llm = ChatOllama(
                    model=MODEL_NAME,
                    temperature=0.3,
                    base_url="http://localhost:11434"
                )
                
                # Retrieval Chain
                qa_chain = RetrievalQA.from_chain_type(
                    llm=llm,
                    chain_type="stuff",
                    retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
                    return_source_documents=True
                )
                
                # Sorgu İşleme
                response = qa_chain.invoke({"query": prompt})
                answer = response['result']
                source_docs = response['source_documents']
                
                # Cevabı Göster
                message_placeholder.markdown(answer)
                
                # Kaynakları Göster
                with st.expander("📚 Kaynakça / Referanslar"):
                    for i, doc in enumerate(source_docs):
                        source_name = os.path.basename(doc.metadata.get('source', 'Bilinmiyor'))
                        page_num = doc.metadata.get('page', 0)
                        st.markdown(f"**{i+1}.** `{source_name}` (Sayfa: {page_num})")
                        st.caption(f"...{doc.page_content[:200]}...") 
                
                # Geçmişe ekle
                st.session_state.messages.append({"role": "assistant", "content": answer})
                
            except Exception as e:
                st.error(f"Sistem hatası: {e}")