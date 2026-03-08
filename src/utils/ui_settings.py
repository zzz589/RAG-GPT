"""
UI 设置管理

管理 Gradio 界面的设置和交互
"""
import gradio as gr  # Gradio 库


class UISettings:
    """
    UI 设置管理类

    提供静态方法用于管理 UI 组件，如侧边栏的显示/隐藏
    """

    @staticmethod
    def toggle_sidebar(state):
        """
        切换侧边栏的显示状态

        参数:
            state: 侧边栏的当前状态

        返回:
            Tuple: 包含更新后的 UI 组件状态和新状态
        """
        state = not state  # 切换状态
        return gr.update(visible=state), state  # 返回更新后的组件和新状态

    @staticmethod
    def feedback(data: gr.LikeData):
        """
        处理用户对生成响应的反馈

        参数:
            data (gr.LikeData): 包含用户反馈的 Gradio LikeData 对象
        """
        if data.liked:
            print("用户点赞了这个响应: " + data.value)
        else:
            print("用户点踩了这个响应: " + data.value)
