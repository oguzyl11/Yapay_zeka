import os
from typing import List

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI


# .env içindeki GOOGLE_API_KEY vb. değişkenleri yükle
load_dotenv()


def init_page():
    st.set_page_config(page_title="Single Source RAG Demo", page_icon="📄", layout="wide")
    st.title("📄 Single Source RAG - PDF Soru Cevap")
    st.markdown(
        """
Bu uygulama, yüklediğiniz **tek bir PDF** belgesine dayanarak sorularınızı yanıtlar.

**Özellikler:**
- PDF yükleme
- RecursiveCharacterTextSplitter ile parçalama (chunk size: 1000, overlap: 200)
- Geçici (in-memory) FAISS vektör veritabanı
- Yanıtlar sadece belgedeki bilgiye dayanır
- Yanıtlar madde madde gösterilir
- Kullanılan kaynak parçalar (source documents) altta listelenir
- "Sohbeti Temizle" butonu
"""
    )


def load_and_split_pdf(file_path: str, filename: str):
    """Tek bir PDF dosyasını yükle, parçala ve metadata'ya dosya adını ekle."""
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    # Her belgeye hangi dosyadan geldiğini yaz
    for d in docs:
        d.metadata = d.metadata or {}
        d.metadata["filename"] = filename

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    split_docs = splitter.split_documents(docs)
    return split_docs


def build_vectorstore(docs):
    # Yerel / ücretsiz gömlemeler (Gemini kotasına takılmamak için)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore


def build_llm(provider: str):
    """
    Seçilen sağlayıcıya göre LLM oluştur.
    Bu sürümde senin isteğin doğrultusunda sadece Gemini (ChatGoogleGenerativeAI) kullanılıyor.
    """
    # Google AI Studio örneğinde verdiğin geçerli model adı:
    # model="gemini-2.5-flash"
    return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)


def get_weather_info() -> str:
    """
    Basit bir hava durumu fonksiyonu.
    Gerçek bir API kullanılmıyorsa sabit/mocksal bir metin döndürür.
    İstersen burayı gerçek bir hava durumu API çağrısıyla değiştirebilirsin.
    """
    # Burada istersen ortam değişkenine göre gerçek API çağrısı da yapabilirsin.
    return "Bugün hava güneşli, yaklaşık 25 derece ve hafif rüzgarlı."


def ensure_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []  # (role, content)
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None
    if "retriever" not in st.session_state:
        st.session_state.retriever = None
    if "llm" not in st.session_state:
        st.session_state.llm = None
    if "sources" not in st.session_state:
        st.session_state.sources = []
    if "llm_provider" not in st.session_state:
        # Varsayılan olarak Gemini seçili (isteğine uygun)
        st.session_state.llm_provider = "Gemini"
    if "k" not in st.session_state:
        # Varsayılan getirilecek parça sayısı
        st.session_state.k = 4
    if "search_type" not in st.session_state:
        # Varsayılan arama tipi
        st.session_state.search_type = "Similarity Search"


def clear_chat():
    st.session_state.messages = []
    st.session_state.sources = []


def handle_pdf_upload(uploaded_files):
    """Birden fazla PDF dosyasını yükle, parçala ve tek bir vektör veritabanında birleştir."""
    if not uploaded_files:
        return None, None, None, None

    all_docs = []

    # Her dosyayı ayrı ayrı kaydet ve parçala
    for idx, uploaded_file in enumerate(uploaded_files):
        temp_path = f"temp_uploaded_{idx}.pdf"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        docs = load_and_split_pdf(temp_path, uploaded_file.name)
        all_docs.extend(docs)

    with st.spinner("PDF'ler yükleniyor ve işleniyor..."):
        vectorstore = build_vectorstore(all_docs)

        # Arama tipi ve k değeri, sidebar'daki ayarlardan
        search_type_internal = "mmr" if st.session_state.search_type == "MMR (Maximal Marginal Relevance)" else "similarity"
        retriever = vectorstore.as_retriever(
            search_type=search_type_internal,
            search_kwargs={"k": st.session_state.k},
        )

        llm = build_llm(st.session_state.llm_provider)

    return vectorstore, retriever, llm, "multiple"


def render_sidebar():
    st.sidebar.header("Ayarlar")
    st.sidebar.markdown("Önce bir PDF yükleyin, sonra sohbet alanından soru sorun.")

    uploaded_files = st.sidebar.file_uploader(
        "PDF(ler) yükle",
        type=["pdf"],
        help="Bir veya birden fazla PDF dosyası seçin",
        accept_multiple_files=True,
    )

    # Kaç adet parça (chunk) getirileceğini seç (k)
    k_value = st.sidebar.slider(
        "Getirilecek parça (chunk) sayısı (k)",
        min_value=3,
        max_value=6,
        value=int(st.session_state.k),
        step=1,
        help="Soru için kullanılacak en ilgili parça sayısı.",
    )
    st.session_state.k = k_value

    # Arama tipi seçimi
    search_type = st.sidebar.radio(
        "Arama tipi",
        options=["Similarity Search", "MMR (Maximal Marginal Relevance)"],
        index=0 if st.session_state.search_type == "Similarity Search" else 1,
        help="Similarity: en benzer parçalar; MMR: hem benzer hem çeşitli parçalar.",
    )
    st.session_state.search_type = search_type

    # LLM sağlayıcısı seçimi (Gemini / OpenAI)
    provider = st.sidebar.radio(
        "LLM sağlayıcısı",
        options=["Gemini", "OpenAI"],
        index=0 if st.session_state.llm_provider == "Gemini" else 1,
        help="Gemini çalışmazsa (404 / quota hatası), OpenAI'yi seçebilirsin.",
    )
    st.session_state.llm_provider = provider

    if st.sidebar.button("Sohbeti/Hafızayı Temizle"):
        clear_chat()

    return uploaded_files


def render_chat_interface():
    st.subheader("Soru - Cevap")

    # Geçmiş mesajları göster
    for role, content in st.session_state.messages:
        if role == "user":
            st.markdown(f"**Kullanıcı:** {content}")
        else:
            st.markdown(f"**Asistan:**\n{content}")

    question = st.text_input("Sorunuz:", placeholder="Belgeyle ilgili bir soru yazın...")

    ask_button = st.button("Sor")

    if ask_button and question:
        if st.session_state.retriever is None or st.session_state.llm is None:
            st.warning("Lütfen önce bir PDF yükleyin.")
            return

        st.session_state.messages.append(("user", question))

        with st.spinner("Cevap hazırlanıyor..."):
            # İlgili dökümanları bul (LangChain v0.3 retriever arayüzü)
            docs = st.session_state.retriever.invoke(question)

            context = "\n\n".join(d.page_content for d in docs)

            # Harici tool / API: hava durumu bilgisi
            weather_info = get_weather_info()

            # Hafıza: önceki sohbet geçmişini st.session_state.messages üzerinden oluştur
            history_lines = []
            for role, content in st.session_state.messages[:-1]:  # son kullanıcı mesajı hariç önceki geçmiş
                prefix = "Kullanıcı" if role == "user" else "Asistan"
                history_lines.append(f"{prefix}: {content}")
            history_text = "\n".join(history_lines)

            prompt = f"""
Sen sadece kullanıcı tarafından yüklenen PDF belgelerine, verilen hava durumu bilgisine
ve kullanıcının sohbet geçmişine dayalı cevap veren bir asistansın.
Sana verilen belge özeti, hava durumu bilgisi ve sohbet geçmişi dışındaki hiçbir bilgiyi kullanma.

Kurallar:
- Cevaplarını **sadece** sana verilen bağlamdan (belgeler), hava durumu ve sohbet geçmişinden üret.
- Eğer cevap bu bağlamlarda yoksa **yalnızca** "Bilmiyorum" de, asla uydurma.
- Cevaplarını **kısa ve öz** tut.
- Çıktı formatın kesinlikle şu olsun:
  1. Önce cevabın tamamını özetleyen **yalnızca 1 cümlelik kısa bir özet** yaz.
  2. Ardından detayları **madde madde (bullet points)** olarak sırala.
- Giriş, sonuç, selamlama vb. ek metinler yazma; doğrudan istenen formatla başla.
- Kullanıcının önceki mesajlarını ve sohbet geçmişini dikkate alarak cevap ver.

Aşağıda sana üç tür bağlam veriliyor:

1) Sohbet Geçmişi:
{history_text}

2) Belge Özeti (PDF'lerden alınan parçalar):
{context}

3) Hava Durumu Bilgisi:
{weather_info}

Kullanıcı sorusu:
{question}

Türkçe cevap ver ve hem sohbet geçmişi, hem belge özeti, hem hava durumu bilgisini birlikte kullanarak soruyu cevapla.
"""
            llm_response = st.session_state.llm.invoke(prompt)

        # Chat model dönüş tipi AIMessage; içeriği content alanında
        answer = getattr(llm_response, "content", str(llm_response))
        source_docs = docs
        st.session_state.sources = source_docs

        # Cevabı madde madde göster (LLM zaten madde madde üretmeli, yine de güvene almak için işleriz)
        bullets = []
        for line in answer.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(("-", "*")):
                bullets.append(line)
            else:
                bullets.append(f"- {line}")

        formatted_answer = "\n".join(bullets)
        st.session_state.messages.append(("assistant", formatted_answer))

        st.markdown("**Asistan:**")
        st.markdown(formatted_answer)

        # Kaynak parçaları göster
        if source_docs:
            st.markdown("---")
            st.markdown("**Kullanılan Kaynaklar:**")
            for i, doc in enumerate(source_docs, start=1):
                meta = doc.metadata or {}
                page = meta.get("page", "Bilinmiyor")
                filename = meta.get("filename")
                # Eğer filename metadata'da yoksa, varsa 'source' yolundan türet
                if not filename and meta.get("source"):
                    filename = os.path.basename(meta["source"])
                if not filename:
                    filename = "Bilinmeyen Dosya"

                st.markdown(f"- **Kaynak {i}:**")
                st.markdown(f"  - Dosya: `{filename}`")
                st.markdown(f"  - Sayfa: {page}")
                with st.expander(f"Kaynak {i} parçasını göster"):
                    st.write(doc.page_content)


def main():
    init_page()
    ensure_session_state()

    # Seçili sağlayıcıya göre uygun API anahtarı uyarısı
    if st.session_state.llm_provider == "Gemini":
        if "GOOGLE_API_KEY" not in os.environ or not os.environ["GOOGLE_API_KEY"]:
            st.warning(
                "Gemini kullanmak için ortam değişkeni `GOOGLE_API_KEY` ayarlayın. "
                "Çalışmazsa, soldan LLM sağlayıcısını OpenAI olarak değiştirebilirsiniz."
            )
    else:
        if "OPENAI_API_KEY" not in os.environ or not os.environ["OPENAI_API_KEY"]:
            st.warning(
                "OpenAI kullanmak için ortam değişkeni `OPENAI_API_KEY` ayarlayın."
            )

    uploaded_files = render_sidebar()

    # Eğer yeni PDF(ler) yüklendiyse, vektör veritabanını ve retriever'ı yeniden oluştur
    if uploaded_files:
        current_signature = tuple(sorted(f.name for f in uploaded_files))
        if "last_files_signature" not in st.session_state or st.session_state.get("last_files_signature") != current_signature:
            st.session_state.messages = []
            st.session_state.sources = []

            vectorstore, retriever, llm, _ = handle_pdf_upload(uploaded_files)
            st.session_state.vectorstore = vectorstore
            st.session_state.retriever = retriever
            st.session_state.llm = llm
            st.session_state.last_files_signature = current_signature

    render_chat_interface()


if __name__ == "__main__":
    main()


