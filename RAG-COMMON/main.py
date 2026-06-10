from tool import VectorLibrary, get_completion, to_pinyin

# 创建向量库对象
vector_db = VectorLibrary()
ALLOWED_EXTENSIONS = {'docx', 'pdf',}


def allowed_file(filename:str)-> bool:
    """
    检查文件是否是允许的类型
    :param filename: 文件名
    :return: bool
    """
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@to_pinyin
def save_to_milvus(file_path, collection_name):
    print('-' * 100)
    print('正在存入文档：filepath:', file_path)
    print('正在存入文档：collection_name:', collection_name)
    documents = ''

    # 判断文件格式，读取文件内容
    if file_path.endswith('.docx') or file_path.endswith('.doc'):
        # 读取Word文件，并对文档分块
        documents = vector_db.extract_text_from_docx(file_path)

    if not documents:
        return '读取文件内容为空'

    # 存入向量数据库
    vector_db.add_document(documents, collection_name)
@to_pinyin
def rag_chat(user_query, collection_name, n_results=10):
    print('正在检索文档：collection_name:', collection_name)

    # 1.检索知识库
    search_results = vector_db.search_similar_documents(user_query, collection_name=collection_name, n_results=n_results)
    print('search_results:', search_results)
    print('-' * 100)

    # 2. 构建 Prompt-增强
    contexts = []
    if search_results and len(search_results) > 0:
        for item in search_results[0]:
            # 从实体中取出 content 字段
            contexts.append(item.entity.get("content", ""))

    info = "\n".join(contexts)
    query = user_query

    prompt = f"""
        你是一个问答机器人。
        你的任务是根据下述给定的已知信息回答用户问题。
        确保你的回复完全依据下述已知信息。不要编造答案。
        如果下述已知信息不足以回答用户的问题，请直接回复"我无法回答您的问题"。

        已知信息:
        {info}

        ----
        用户问：
        {query}

        请用中文回答用户问题。
        """
    print('prompt:', prompt)
    print('-' * 100)

    # 3. 调用 LLM-生成答案
    response = get_completion(prompt)
    return response