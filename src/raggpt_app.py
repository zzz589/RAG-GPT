"""
RAG-GPT 主应用界面

使用 Gradio 构建的交互式 Web 界面，用于与文档进行对话
支持三种模式：
1. 预处理文档 - 使用预先处理的文档库（也可以上传文件）
2. 上传文档用于 RAG - 实时上传并处理文档
3. 上传文档获取摘要 - 生成文档完整摘要
"""
import os
# 禁用 Gradio 分析功能，避免网络连接超时错误
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr
from utils.upload_file import UploadFile  # 处理文件上传
from utils.chatbot import ChatBot        # 聊天机器人核心逻辑
from utils.ui_settings import UISettings  # UI 相关设置


# 创建 Gradio 应用实例
with gr.Blocks() as demo:
    # 创建选项卡
    with gr.Tabs():
        # 主选项卡 - RAG-GPT
        with gr.TabItem("RAG-GPT"):
            ##############
            # 第一行：聊天区域
            ##############
            with gr.Row() as row_one:
                # 参考资料栏
                with gr.Column(visible=True) as reference_bar:
                    # 使用 Markdown 组件显示参考资料
                    ref_output = gr.Markdown()
                    # 注释掉的 Textbox 版本，可根据需要启用
                    # ref_output = gr.Textbox(
                    #     lines=22,
                    #     max_lines=22,
                    #     interactive=False,
                    #     type="text",
                    #     label="References",
                    #     show_copy_button=True
                    # )

                # 聊天机器人输出区域
                with gr.Column() as chatbot_output:
                    # 创建聊天机器人组件
                    chatbot = gr.Chatbot(
                        [],  # 初始空对话
                        elem_id="chatbot",  # HTML 元素 ID
                        bubble_full_width=False,  # 气泡宽度自适应
                        height=500,  # 聊天区域高度
                        avatar_images=(
                            ("images/AI_RT.png"), "images/openai_.png"),  # 头像图片
                        # render=False  # 延迟渲染（可选）
                    )
                    # 添加点赞/点踩功能
                    chatbot.like(UISettings.feedback, None, None)
            ##############
            # 第二行：输入区域
            ##############
            with gr.Row():
                # 文本输入框
                input_txt = gr.Textbox(
                    lines=4,  # 文本框高度（行数）
                    scale=8,  # 缩放比例
                    placeholder="Enter text and press enter, or upload PDF files",  # 占位符
                    container=False,  # 无边框容器
                )

            ##############
            # 第三行：控制区域
            ##############
            with gr.Row() as row_two:
                # 提交文本按钮
                text_submit_btn = gr.Button(value="Send")
                # 侧边栏状态（默认隐藏）
                sidebar_state = gr.State(False)
                # 切换参考资料栏按钮
                btn_toggle_sidebar = gr.Button(value="Show References")
                # 绑定按钮点击事件 - 切换参考资料栏显示状态
                btn_toggle_sidebar.click(UISettings.toggle_sidebar, [sidebar_state], [
                    reference_bar, sidebar_state])
                # 文件上传按钮
                upload_btn = gr.UploadButton(
                    "📁 Upload PDF",  # 按钮文本
                    file_types=['.pdf', '.doc'],  # 支持的文件类型
                    file_count="multiple"  # 支持多文件上传
                )
                # 温度调节滑块（控制 AI 回答的创造性）
                temperature_bar = gr.Slider(
                    minimum=0,  # 最小值（最保守）
                    maximum=1,  # 最大值（最创新）
                    value=0,    # 默认值（保守）
                    step=0.1,   # 步长
                    label="Temperature",  # 标签
                    info="Choose between 0 and 1"  # 提示信息
                )
                # RAG 模式下拉菜单
                rag_with_dropdown = gr.Dropdown(
                    label="RAG with",  # 标签
                    choices=[
                        "Preprocessed doc",               # 预处理文档（也可以上传文件）
                        "Upload doc: Process for RAG",    # 上传文档用于 RAG
                        "Upload doc: Give Full summary"   # 上传文档获取摘要
                    ],
                    value="Preprocessed doc"  # 默认值
                )
                # 清空按钮
                clear_button = gr.ClearButton([input_txt, chatbot])
            ##############
            # 事件处理
            ##############
            # 文件上传事件
            file_msg = upload_btn.upload(
                fn=UploadFile.process_uploaded_files,  # 处理函数
                inputs=[upload_btn, chatbot, rag_with_dropdown],  # 输入参数
                outputs=[input_txt, chatbot],  # 输出参数
                queue=False  # 不使用队列
            )

            # 文本提交事件（按回车）
            txt_msg = input_txt.submit(
                fn=ChatBot.respond,  # 处理函数
                inputs=[chatbot, input_txt, rag_with_dropdown, temperature_bar],  # 输入参数
                outputs=[input_txt, chatbot, ref_output],  # 输出参数
                queue=True  # 使用队列
            )

            # 文本提交事件（点击按钮）
            txt_msg = text_submit_btn.click(
                fn=ChatBot.respond,  # 处理函数
                inputs=[chatbot, input_txt, rag_with_dropdown, temperature_bar],  # 输入参数
                outputs=[input_txt, chatbot, ref_output],  # 输出参数
                queue=True  # 使用队列
            )


# 主入口
if __name__ == "__main__":
    # 启动 Gradio 应用
    demo.launch()
