from functools import wraps
from docx import Document
from pymilvus import MilvusClient
from pypinyin import pinyin, Style
from models import get_normal_client
from langchain_text_splitters import RecursiveCharacterTextSplitter
from Base_config import *


# 访问大语言模型用于生成回复
def get_completion(prompt,model=ALI_TONGYI_LARGE_LANGUAGE_MODEL):
    messages = [{"role": "user", "content": prompt}]
    client = get_normal_client()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,  # 模型输出的随机性，0 表示随机性最小
    )
    return response.choices[0].message.content


# 向量库类（方便管理）
class VectorLibrary:

    def __init__(self):
        self.milvus_client = MilvusClient("./milvus.db")  # 创建一个轻量milvus数据库
        self.client = get_normal_client()        # 创建一个openai客户端

    def get_embeddings_model(self,text,model=ALI_TONGYI_EMBEDDING_V4)-> list:
        """
        使用模型进行向量化
        :param text: 文本
        :param model: 模型名称
        :return: 向量化后的文本
        """
        data = self.client.embeddings.create(input=text, model=model).data
        return [x.embedding for x in data]


    def add_document(self, documents, collection_name):
        """
        将文件上传到向量库
        :param documents: 文件
        :param collection_name: 向量库名称
        :return: None
        """
        # 创建向量库
        self.milvus_client.create_collection(
            collection_name=collection_name,
            dimension=1024,
            auto_id=True,
            metric_type="COSINE"
            )
        batch_size = 10
        # 批量向量化，添加文档
        for i in range(0, len(documents), batch_size):  # 取0，10，20，30
            batch_docs = documents[i: i + batch_size]
            vectors = self.get_embeddings_model(batch_docs)
            data = [
                {"vector": vec, "content": text}
                for vec, text in zip(vectors, batch_docs)
            ]
            self.milvus_client.insert(
                collection_name,
                data
            )




    def extract_text_from_docx(self,filename):
        '''从 DOCX 文件中提取文字用于分块'''
        full_text = ''
        # 打开并读取文档
        doc = Document(filename)
        # 提取全部文本
        for para in doc.paragraphs:
            if para.text.strip():
                full_text += para.text + '\n'

        # 分块
        splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
        documents = splitter.split_text(full_text)

        print("documents:", documents)
        return documents
    def get_or_create_collection(self, collection_name, dimension=1024):
        # 1. 官方方法：判断集合是否存在
        if not self.milvus_client.has_collection(collection_name):
            # 2. 官方方法：不存在则创建
            self.milvus_client.create_collection(
                collection_name=collection_name,
                dimension=dimension,  # 向量维度必须填
                auto_id=True,
                metric_type="COSINE"
            )
        # 3. 返回集合（官方不需要“获取”，直接用 client 操作）
        self.milvus_client.load_collection(collection_name)
        return collection_name

    def search_similar_documents(self, query, collection_name, n_results=5, model=ALI_TONGYI_EMBEDDING_V4):
        """
        搜索相似的文档
        :param query: 查询文本
        :param collection_name: 向量库名称
        :param n_results: 返回的相似文档数量
        :param model: 向量模型
        :return: 相似文档
        """
        '''检索向量数据库'''
        print('search: collection_name:', collection_name)
        self.get_or_create_collection(collection_name)
        # 把向量库从硬盘加载到内存，使其可以被检索，不加载只能存储，不能检索
        self.milvus_client.load_collection(collection_name)

        results = self.milvus_client.search(
            collection_name=collection_name,
            data=self.get_embeddings_model([query], model),  # 这里修改！
            limit=n_results,
            output_fields=["content"]  # 将向量库中对应的content的原文数据拿出
        )
        return results

def to_pinyin(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        # 1. 安全获取 collection_name（兼容位置参数 + 关键字参数）
        if 'collection_name' in kwargs:
            # 关键字传参走这里
            cn = kwargs['collection_name']
        else:
            # 位置传参走这里（第二个参数）
            cn = args[1]

        # 2. 清理字符
        cn = cn.replace('.', '')

        # 3. 转拼音
        pinyin_list = pinyin(cn, style=Style.NORMAL, heteronym=False)
        pinyin_name = ''.join([word[0].lower() for word in pinyin_list])

        # 4. 塞回去
        if 'collection_name' in kwargs:
            kwargs['collection_name'] = pinyin_name
        else:
            # 修改位置参数
            args = list(args)
            args[1] = pinyin_name
            args = tuple(args)

        return fn(*args, **kwargs)
    return wrapper