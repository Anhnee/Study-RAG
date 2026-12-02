"""Streamlit UI. Start with: streamlit run app.py"""
from __future__ import annotations
import os
from dotenv import load_dotenv
import streamlit as st
from studyrag.storage import corpus_key
from studyrag.pipeline import StudyRAG
from studyrag.generation import DEFAULT_MODEL, GeminiGenerator

load_dotenv()

st.set_page_config(page_title='StudyRAG',page_icon='📚',layout='wide')
st.title('📚 StudyRAG')
st.caption('PDF → Làm sạch → Chunking → Embedding/Index → Hybrid Search → Context → Gemini')
with st.sidebar:
    model=st.text_input('Gemini model',value=os.getenv('GEMINI_MODEL',DEFAULT_MODEL))
    if os.getenv('GEMINI_API_KEY'):
        st.caption('Đã cấu hình GEMINI_API_KEY.')
    else:
        st.warning('Thêm GEMINI_API_KEY vào .env trước khi hỏi đáp.')
    st.caption('Khi hỏi đáp, câu hỏi và các đoạn context được gửi tới Google Gemini.')
    files=st.file_uploader('Tải PDF',type=['pdf'],accept_multiple_files=True)
    strategy=st.selectbox('Chunking',['recursive','fixed'])
    size=st.slider('Chunk size',250,1500,750,50)
    overlap=st.slider('Overlap',0,min(250,size-1),100,25)
    top_k=st.slider('Top-K',3,12,6)
    rerank=st.checkbox('Bật Cross-Encoder Reranker (lần đầu có thể tải chậm)',value=False)
    build=st.button('Xử lý tài liệu',type='primary',use_container_width=True)
    if st.button('Xóa phiên',use_container_width=True):
        st.session_state.clear()
        st.rerun()

if build:
    if not files:
        st.warning('Hãy tải ít nhất một PDF.')
    else:
        try:
            inputs=[(file.name,file.getvalue()) for file in files]
            with st.spinner('Đang nạp tài liệu hoặc mở lại chỉ mục đã lưu...'):
                st.session_state.rag=StudyRAG.from_files(inputs,strategy,size,overlap)
            st.session_state.messages=[]
            st.session_state.signature=corpus_key(inputs,strategy,size,overlap)
            st.success(f'Đã xử lý {len(st.session_state.rag.pages)} trang, {len(st.session_state.rag.chunks)} chunks. Chỉ mục lưu tại {st.session_state.rag.index_directory}.')
        except Exception as error:
            st.error(f'Không xử lý được PDF: {error}')

rag=st.session_state.get('rag')
if rag is None:
    st.info('Upload PDF ở thanh bên và chọn “Xử lý tài liệu” để bắt đầu.')
    st.stop()
if files and corpus_key([(f.name,f.getvalue()) for f in files],strategy,size,overlap)!=st.session_state.get('signature'):
    st.warning('Danh sách PDF đã thay đổi. Hãy nhấn “Xử lý tài liệu” để cập nhật index.')
    st.stop()
st.caption(f'{len(rag.pages)} trang • {len(rag.chunks)} chunks • {rag.strategy} • chỉ mục được lưu để tái sử dụng')
for item in st.session_state.get('messages',[]):
    with st.chat_message(item['role']):
        st.markdown(item['text'])
        for source in item.get('sources',[]):
            st.caption(f"[{source['id']}] {source['source']} • Trang PDF {source['page']}")
question=st.chat_input('Đặt câu hỏi về tài liệu…')
if question:
    st.session_state.setdefault('messages',[]).append({'role':'user','text':question})
    with st.chat_message('user'): st.write(question)
    with st.chat_message('assistant'):
        try:
            with st.spinner('Đang tìm kiếm, tạo context và gọi Gemini…'):
                result=rag.ask(question,top_k=top_k,rerank=rerank,
                               generator=GeminiGenerator(model=model.strip() or DEFAULT_MODEL))
            st.markdown(result['answer'])
            for source in result['sources']:
                st.caption(f"[{source['id']}] {source['source']} • Trang PDF {source['page']}")
            with st.expander('Nguồn Gemini đã dẫn'):
                for source in result['sources']:
                    st.caption(f"[{source['id']}] {source['source']} • Trang PDF {source['page']}")
                    st.text(source['text'])
            with st.expander('Context gửi tới Gemini'):
                st.code(result['context'],language='json')
            with st.expander('Top-K đã truy xuất'):
                for h in result['retrieved_chunks']:
                    st.caption(f"{h['source']} • Trang {h['page']} • {h['chunk_id']} • {h['score']:.3f}")
                    st.text(h['text'][:1200])
            st.session_state['messages'].append({'role':'assistant','text':result['answer'],
                                                  'sources':result['sources']})
        except Exception as error:
            st.error(f'Không thể trả lời: {error}')
