from main import save_to_milvus, allowed_file, rag_chat
import os
import re
from flask import Flask, request, render_template, redirect, flash
from werkzeug.utils import secure_filename
app = Flask(__name__)
app.secret_key = "my_rag_project_123456"
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
collection_name = "demo"
# 设置上传文件路径
if not os.path.exists('uploads'):
    os.mkdir('uploads')
app.config['UPLOAD_FOLDER'] = 'uploads'


#------------------------------------------------------------------------------------------#
#----------------------------------------文件上传--------------------------------------------#
@app.route('/document_upload/', methods=['GET', 'POST'])
def document_upload():
    # GET 请求：返回上传页面
    if request.method == 'GET':
        return render_template('upload.html')

    # POST 请求：处理文件上传
    if request.method == 'POST':
        # 1. 获取文件
        file = request.files.get('file')
        if not file or file.filename == '':
            flash("没有选择文件")
            return redirect(request.url)

        # 2. 验证文件类型
        if file and allowed_file(file.filename):
            # 3. 拼接保存路径
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(file_path)

            # 4. 提取文件名作为集合名（重要修复）
            global collection_name
            collection_name = re.split(r'[/\\]', file.filename)[-1]  # 取最后一段返回文件名
            print('collection_name:', collection_name)

            # 5. 存入向量库
            try:
                save_to_milvus(file_path, collection_name)
                flash(f"文件 {file.filename} 上传并向量化成功！")
            except Exception as e:
                flash(f"存入向量库失败：{str(e)}")

            return redirect(request.url)
        else:
            flash("不支持的文件格式")
            return redirect(request.url)

    return render_template('upload.html')
#------------------------------------------------------------------------------------------#
#----------------------------------------切换文档--------------------------------------------#

@app.route('/collection/', methods=['GET', 'POST'])
def switch_document():
    global collection_name
    if request.method == 'GET':
        name_list = os.listdir('uploads')
        if name_list:
            return {'name_list': name_list, 'collection_name': collection_name}
        else:
            return {'name_list': [], 'collection_name': collection_name}
    elif request.method == 'POST':
        collection_name = request.json.get('collection_name')
        print('文档切换成了：', collection_name)
        # return {'status': 200, 'message': 'ok'}
        return redirect('/chat/')  # 跳转

    return redirect(request.url)

#------------------------------------------------------------------------------------------#
#----------------------------------------聊天界面--------------------------------------------#


@app.route('/', methods=['GET'])
@app.route('/chat/', methods=['GET', 'POST'])
def chat():
    if request.method == 'GET':
        return render_template('chat.html')
    elif request.method == 'POST':
        message = request.json.get('message')
        if message:
            response = rag_chat(message, collection_name,n_results=10)
            return {'response': response}
        else:
            return "不知道"
    return redirect(request.url)


if __name__ == '__main__':
    app.run(debug=True,use_reloader=False)




