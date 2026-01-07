import time
import tempfile
import re
import os
import base64
import torch
import numpy as np
from PIL import Image
import requests
from io import BytesIO
from typing import List, Union
import traceback
import subprocess
import json
import urllib.request
import urllib.parse

class GeminiImageGenerator:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True}),
                "api_key": ("STRING", {"default": "", "multiline": False, "placeholder": "Enter your Google AI API key"}),
                "base_url": ([
                    "https://api.easyart.cc"
                ], {"default": "https://api.easyart.cc"}),
                "model_name": ([
                    "gemini-3-pro-image-preview",
                    "gemini-3-pro-image-preview-2k",
                    "gemini-3-pro-image-preview-4k",
                    "自定义输入 (Custom Input)"
                ], {"default": "gemini-3-pro-image-preview"}),
                "custom_model_name": ("STRING", {"default": "", "multiline": False, "placeholder": "输入自定义模型名称"}),
                "aspect_ratio": ([
                    "Free (自由比例)",
                    "Landscape (横屏)",
                    "Portrait (竖屏)",
                    "Square (方形)",
                ], {"default": "Free (自由比例)"}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.1}),
            },
            "optional": {
                "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
                "image1": ("IMAGE",),
                "image2": ("IMAGE",),
                "image3": ("IMAGE",),
                "image4": ("IMAGE",),
                "image5": ("IMAGE",),
                "image6": ("IMAGE",),
                "image7": ("IMAGE",),
                "image8": ("IMAGE",),
                "image9": ("IMAGE",),
                "image10": ("IMAGE",),
                "image11": ("IMAGE",),
                "image12": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "API Respond")
    FUNCTION = "generate_image"
    CATEGORY = "Google-Gemini"
    
    def __init__(self):
        """初始化日志系统和API密钥存储"""
        self.log_messages = []  # 全局日志消息存储
        # 获取节点所在目录
        self.node_dir = os.path.dirname(os.path.abspath(__file__))
        self.key_file = os.path.join(self.node_dir, "gemini_api_key.txt")
        self.url_file = os.path.join(self.node_dir, "gemini_base_url.txt")
        self.model_file = os.path.join(self.node_dir, "gemini_model_name.txt")
    
    def log(self, message):
        """全局日志函数：记录到日志列表"""
        if hasattr(self, 'log_messages'):
            self.log_messages.append(message)
        return message
    
    def get_api_key(self, user_input_key):
        """获取API密钥，优先使用用户输入的密钥"""
        # 如果用户输入了有效的密钥，使用并保存
        if user_input_key and len(user_input_key) > 10:
            self.log("使用用户输入的API密钥")
            # 保存到文件中
            try:
                with open(self.key_file, "w") as f:
                    f.write(user_input_key)
                self.log("已保存API密钥到节点目录")
            except Exception as e:
                self.log(f"保存API密钥失败: {e}")
            return user_input_key
            
        # 如果用户没有输入，尝试从文件读取
        if os.path.exists(self.key_file):
            try:
                with open(self.key_file, "r") as f:
                    saved_key = f.read().strip()
                if saved_key and len(saved_key) > 10:
                    self.log("使用已保存的API密钥")
                    return saved_key
            except Exception as e:
                self.log(f"读取保存的API密钥失败: {e}")
                
        # 如果都没有，返回空字符串
        self.log("警告: 未提供有效的API密钥")
        return ""

    def tensor2pil(self,image: torch.Tensor) -> List[Image.Image]:
        """
        Convert tensor to PIL image(s), matching ComfyUI's implementation.

        Args:
            image: Tensor with shape [B, H, W, 3] or [H, W, 3], values in range [0, 1]

        Returns:
            List[Image.Image]: List of PIL Images
        """
        batch_count = image.size(0) if len(image.shape) > 3 else 1
        if batch_count > 1:
            out = []
            for i in range(batch_count):
                out.extend(self.tensor2pil(image[i]))
            return out

        # Convert tensor to numpy array, scale to [0, 255], and clip values
        numpy_image = np.clip(255.0 * image.cpu().numpy().squeeze(), 0, 255).astype(np.uint8)

        # Convert numpy array to PIL Image
        return [Image.fromarray(numpy_image)]

    def pil2tensor(self,image: Union[Image.Image, List[Image.Image]]) -> torch.Tensor:
        """
        Convert PIL image(s) to tensor, matching ComfyUI's implementation.

        Args:
            image: Single PIL Image or list of PIL Images

        Returns:
            torch.Tensor: Image tensor with values normalized to [0, 1]
        """
        if isinstance(image, list):
            if len(image) == 0:
                return torch.empty(0)
            return torch.cat([self.pil2tensor(img) for img in image], dim=0)

        # Convert PIL image to RGB if needed
        if image.mode == 'RGBA':
            image = image.convert('RGB')
        elif image.mode != 'RGB':
            image = image.convert('RGB')

        # Convert to numpy array and normalize to [0, 1]
        img_array = np.array(image).astype(np.float32) / 255.0

        # Return tensor with shape [1, H, W, 3]
        return torch.from_numpy(img_array)[None,]

    def get_base_url(self, user_input_url):
        """获取Base URL，优先使用用户输入的URL"""
        # 如果用户输入了有效的URL，使用并保存
        if user_input_url and user_input_url.strip():
            url = user_input_url.strip()
            self.log(f"使用用户输入的Base URL: {url}")
            # 保存到文件中
            try:
                with open(self.url_file, "w") as f:
                    f.write(url)
                self.log("已保存Base URL到节点目录")
            except Exception as e:
                self.log(f"保存Base URL失败: {e}")
            return url
            
        # 如果用户没有输入，尝试从文件读取
        if os.path.exists(self.url_file):
            try:
                with open(self.url_file, "r") as f:
                    saved_url = f.read().strip()
                if saved_url:
                    self.log(f"使用已保存的Base URL: {saved_url}")
                    return saved_url
            except Exception as e:
                self.log(f"读取保存的Base URL失败: {e}")
                
        # 默认URL
        default_url = "https://generativelanguage.googleapis.com"
        self.log(f"使用默认Base URL: {default_url}")
        return default_url
    
    def get_model_name(self, user_input_model):
        """获取模型名称，优先使用用户输入的模型"""
        # 如果用户输入了有效的模型名，使用并保存
        if user_input_model and user_input_model.strip():
            model = user_input_model.strip()
            self.log(f"使用用户输入的模型: {model}")
            # 保存到文件中
            try:
                with open(self.model_file, "w") as f:
                    f.write(model)
                self.log("已保存模型名称到节点目录")
            except Exception as e:
                self.log(f"保存模型名称失败: {e}")
            return model
            
        # 如果用户没有输入，尝试从文件读取
        if os.path.exists(self.model_file):
            try:
                with open(self.model_file, "r") as f:
                    saved_model = f.read().strip()
                if saved_model:
                    self.log(f"使用已保存的模型: {saved_model}")
                    return saved_model
            except Exception as e:
                self.log(f"读取保存的模型名称失败: {e}")
                
        # 默认模型
        default_model = "models/gemini-2.0-flash-exp"
        self.log(f"使用默认模型: {default_model}")
        return default_model
    
    def remove_base64_prefix(self, base64_string):
        """移除 base64 字符串的 data URI 前缀"""
        if base64_string.startswith('data:'):
            # 移除 data:image/jpeg;base64, 或类似的前缀
            return base64_string.split(',', 1)[1] if ',' in base64_string else base64_string
        return base64_string

    def extract_image_urls(self,response_text):
        image_pattern = r'!\[.*?\]\((.*?)\)'
        matches = re.findall(image_pattern, response_text)
        if matches:
            return matches[0]
        return None

    def image_url_to_base64(self,image_url):
        """将图片URL指向的资源编码为Base64"""
        try:
            # 发送HTTP GET请求获取图片二进制数据
            response = requests.get(image_url, timeout=30)
            response.raise_for_status()  # 检查HTTP状态码
            # 执行Base64编码
            base64_str = base64.b64encode(response.content).decode('utf-8')
            # 添加Base64图片前缀（可直接在HTML中使用）
            return f"data:image/{response.headers['Content-Type'].split('/')[1]};base64,{base64_str}"
        except Exception as e:
            print(f"处理失败: {str(e)}")
            return None
    def extract_image_base64(self, response_text):
        # image_pattern = r'base64,([A-Za-z0-9+/=]+)'
        image_pattern = r'data:image/[^;]+;base64,([^\)]+)'
        matches = re.findall(image_pattern, response_text)
        if matches:
            base64_str = matches[0]
            return base64_str
        else:
            print("未找到base64字符串")
            return None
    def resize_to_target_size(self, image, target_size):
        """Resize image to target size while preserving aspect ratio with padding"""
        img_width, img_height = image.size
        target_width, target_height = target_size
        width_ratio = target_width / img_width
        height_ratio = target_height / img_height
        scale = min(width_ratio, height_ratio)
        new_width = int(img_width * scale)
        new_height = int(img_height * scale)
        resized_img = image.resize((new_width, new_height), Image.LANCZOS)
        new_img = Image.new("RGB", (target_width, target_height), (255, 255, 255))
        paste_x = (target_width - new_width) // 2
        paste_y = (target_height - new_height) // 2
        new_img.paste(resized_img, (paste_x, paste_y))
        return new_img
    def save_base64_to_file(self, base64_data, prefix="gemini_output"):
        """将 base64 数据保存为本地文件并返回路径"""
        try:
            # 移除可能的 data URI 前缀
            clean_base64 = self.remove_base64_prefix(base64_data)
            
            # 解码 base64 数据
            image_bytes = base64.b64decode(clean_base64)
            
            # 创建临时文件
            timestamp = int(time.time())
            filename = f"{prefix}_{timestamp}.png"
            
            # 获取 ComfyUI 的输出目录
            output_dir = os.path.join(os.path.dirname(os.path.dirname(self.node_dir)), "output")
            if not os.path.exists(output_dir):
                output_dir = tempfile.gettempdir()
            
            filepath = os.path.join(output_dir, filename)
            
            # 保存图像
            with open(filepath, 'wb') as f:
                f.write(image_bytes)
            
            self.log(f"图像已保存到: {filepath}")
            return filepath
            
        except Exception as e:
            self.log(f"保存图像失败: {e}")
            return None
    
    def load_image_from_file(self, filepath):
        """从文件路径加载图像并转换为 ComfyUI 格式"""
        try:
            pil_image = Image.open(filepath)
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            
            # 转换为 ComfyUI 格式
            img_array = np.array(pil_image).astype(np.float32) / 255.0
            img_tensor = torch.from_numpy(img_array).unsqueeze(0)
            
            self.log(f"成功从文件加载图像: {img_tensor.shape}")
            return img_tensor
            
        except Exception as e:
            self.log(f"从文件加载图像失败: {e}")
            return None
    
    def generate_empty_image(self, width=512, height=512):
        """生成标准格式的空白RGB图像张量 - 使用默认尺寸"""
        # 根据比例设置默认尺寸
        empty_image = np.ones((height, width, 3), dtype=np.float32) * 0.2
        tensor = torch.from_numpy(empty_image).unsqueeze(0) # [1, H, W, 3]
        
        self.log(f"创建ComfyUI兼容的空白图像: 形状={tensor.shape}, 类型={tensor.dtype}")
        return tensor
    
    def validate_and_fix_tensor(self, tensor, name="图像"):
        """验证并修复张量格式，确保完全兼容ComfyUI"""
        try:
            # 基本形状检查
            if tensor is None:
                self.log(f"警告: {name} 是None")
                return None
                
            self.log(f"验证 {name}: 形状={tensor.shape}, 类型={tensor.dtype}, 设备={tensor.device}")
            
            # 确保形状正确: [B, C, H, W]
            if len(tensor.shape) != 4:
                self.log(f"错误: {name} 形状不正确: {tensor.shape}")
                return None
                
            if tensor.shape[1] != 3:
                self.log(f"错误: {name} 通道数不是3: {tensor.shape[1]}")
                return None
                
            # 确保类型为float32
            if tensor.dtype != torch.float32:
                self.log(f"修正 {name} 类型: {tensor.dtype} -> torch.float32")
                tensor = tensor.to(dtype=torch.float32)
                
            # 确保内存连续
            if not tensor.is_contiguous():
                self.log(f"修正 {name} 内存布局: 使其连续")
                tensor = tensor.contiguous()
                
            # 确保值范围在0-1之间
            min_val = tensor.min().item()
            max_val = tensor.max().item()
            
            if min_val < 0 or max_val > 1:
                self.log(f"修正 {name} 值范围: [{min_val}, {max_val}] -> [0, 1]")
                tensor = torch.clamp(tensor, 0.0, 1.0)
                
            return tensor
        except Exception as e:
            self.log(f"验证张量时出错: {e}")
            traceback.print_exc()
            return None
    
    def generate_image(self, prompt, api_key, base_url, model_name, custom_model_name, aspect_ratio, temperature, seed=-1,
                       image1=None,image2=None,image3=None,image4=None,image5=None,image6=None,image7=None,image8=None,image9=None,image10=None,image11=None,image12=None):
        """生成图像 - 支持多张参考图片"""
        response_text = ""
        
        # 重置日志消息
        self.log_messages = []
        
        try:
            # 获取API密钥
            actual_api_key = self.get_api_key(api_key)
            
            # 处理Base URL
            actual_base_url = base_url
            self.log(f"使用选择的Base URL: {actual_base_url}")
            
            # 处理模型名称：如果选择了"自定义输入"，使用 custom_model_name；否则使用选择的预设值
            if model_name == "自定义输入 (Custom Input)":
                actual_model_name = custom_model_name.strip() if custom_model_name and custom_model_name.strip() else "gemini-3-pro-image-preview"
                if not actual_model_name or actual_model_name == "":
                    actual_model_name = "gemini-3-pro-image-preview"
                    self.log("警告: 自定义模型名称为空，使用默认值 gemini-3-pro-image-preview")
                self.log(f"使用自定义模型: {actual_model_name}")
            else:
                actual_model_name = model_name if model_name else "gemini-3-pro-image-preview"
                self.log(f"使用选择的模型: {actual_model_name}")
            
            # 保存原始模型名称用于日志
            original_model_name = actual_model_name
            
            # 根据不同的 API 处理模型名称格式
            # 对于 Google 官方 API，需要添加 models/ 前缀（如果不存在）
            if "generativelanguage.googleapis.com" in actual_base_url:
                if not actual_model_name.startswith("models/"):
                    actual_model_name = f"models/{actual_model_name}"
                    self.log(f"为 Google API 添加 models/ 前缀: {original_model_name} -> {actual_model_name}")
            # 对于 aipg.work 和 easyart.cc，确保去掉 models/ 前缀（如果存在）
            elif "aipg.work" in actual_base_url or "easyart.cc" in actual_base_url:
                if actual_model_name.startswith("models/"):
                    actual_model_name = actual_model_name.replace("models/", "", 1)
                    self.log(f"为 aipg.work/easyart.cc 去掉 models/ 前缀: {original_model_name} -> {actual_model_name}")
            
            # 添加调试日志
            self.log(f"最终配置 - URL: {actual_base_url}, 模型: {actual_model_name}")
            
            if not actual_api_key:
                error_message = "错误: 未提供有效的API密钥。请在节点中输入API密钥或确保已保存密钥。"
                self.log(error_message)
                full_text = "## 错误\n" + error_message + "\n\n## 使用说明\n1. 在节点中输入您的Google API密钥\n2. 密钥将自动保存到节点目录，下次可以不必输入"
                return (self.generate_empty_image(512, 512), full_text)  # 使用默认尺寸的空白图像
            
            # 处理种子值
            if seed == -1:
                import random
                seed = random.randint(0, 2147483647)
                self.log(f"生成随机种子值: {seed}")
            else:
                self.log(f"使用指定的种子值: {seed}")
            
            # 直接从选择确定方向和提示词
            if "Free" in aspect_ratio:
                # 不指定任何方向或比例限制
                simple_prompt = f"Create a detailed image of: {prompt}."
            elif "Landscape" in aspect_ratio:
                orientation = "wide rectangular image where width is greater than height"
                simple_prompt = f"Generate the image as a {orientation}.Create a detailed image of: {prompt}."
            elif "Portrait" in aspect_ratio:
                orientation = "tall rectangular image where height is greater than width"
                simple_prompt = f"Generate the image as a {orientation}.Create a detailed image of: {prompt}."
            else:  # Square
                orientation = "square image where width equals height"
                simple_prompt = f"Generate the image as a {orientation}.Create a detailed image of: {prompt}."
            
            # 记录温度设置
            self.log(f"使用温度值: {temperature}，种子值: {seed}")
            
            # 处理参考图像 - 修改为处理多张图片
            parts = []
            reference_images_count = 0
            
            # 首先添加文本提示
            parts.append({"text": simple_prompt})
            # 构建有效图像列表
            all_images = [img for img in [image1, image2, image3, image4,
                                          image5, image6, image7, image8,
                                          image9, image10, image11, image12]
                          if img is not None]
            self.log(f"检测到 图片列表--{all_images}")
            batch_size = len(all_images)
            # 处理参考图像(单张或多张)
            if batch_size > 0:
                try:
                    # 确定图像数量
                    self.log(f"检测到 {batch_size} 张参考图像")
                    # 逐一处理每张图像
                    for i in range(batch_size):
                        # self.log(f"检测到 图片列参数--{all_images[i]} ")
                        # 获取单张图像
                        # input_image = all_images[i].cpu().numpy()
                        # # 转换为PIL图像
                        # input_image = (input_image * 255).astype(np.uint8)
                        # pil_image = Image.fromarray(input_image)

                        # self.log(f"参考图像 {i+1} 处理成功，尺寸: {input_image.width}x{pil_image.height}")
                        pil_image = self.tensor2pil(all_images[i])[0]
                        # 直接在内存中处理，不保存为文件
                        img_byte_arr = BytesIO()
                        pil_image.save(img_byte_arr, format='PNG')
                        img_byte_arr.seek(0)
                        image_bytes = img_byte_arr.read()

                        # 转换为base64编码
                        image_base64 = base64.b64encode(image_bytes).decode('utf-8')

                        # 添加图像部分
                        img_part = {"inline_data": {"mime_type": "image/png", "data": image_base64}}
                        parts.append(img_part)
                        reference_images_count += 1
                    
                    # 如果有参考图像，添加说明
                    if reference_images_count > 0:
                        if reference_images_count == 1:
                            parts[0]["text"] += " Use this reference image as guidance."
                        else:
                            parts[0]["text"] += f" Use these {reference_images_count} reference images as guidance."
                    
                    self.log(f"成功添加 {reference_images_count} 张参考图像到请求中")
                except Exception as img_error:
                    self.log(f"参考图像处理错误: {str(img_error)}")
                    # 如果处理图像出错，只使用文本提示
                    parts = [{"text": simple_prompt}]
            
            # 构建正确的 contents 结构
            contents = [
                {
                    "role": "user",
                    "parts": parts
                }
            ]
            
            # 构建API URL - 根据不同的 base URL 使用不同的格式
            if "generativelanguage.googleapis.com" in actual_base_url:
                # Google 官方 API URL 格式
                api_url = f"{actual_base_url.rstrip('/')}/v1beta/{actual_model_name}:generateContent"
                headers = {
                    "Content-Type": "application/json",
                    "x-goog-api-key": actual_api_key
                }
            elif "aipg.work" in actual_base_url or "easyart.cc" in actual_base_url:
                # aipg.work 和 easyart.cc 使用相同的 URL 格式
                api_url = f"{actual_base_url.rstrip('/')}/v1/messages"
                headers = {
                    "Content-Type": "application/json",
                    "x-api-key": actual_api_key,
                    "anthropic-version": "2023-06-01"
                }
            elif "api.openai.com" in actual_base_url:
                # OpenAI 格式
                api_url = f"{actual_base_url.rstrip('/')}/images/generations"
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {actual_api_key}"
                }
            else:
                # 其他 API (如 Anthropic)
                api_url = f"{actual_base_url.rstrip('/')}/messages"
                headers = {
                    "Content-Type": "application/json",
                    "x-api-key": actual_api_key,
                    "anthropic-version": "2023-06-01"
                }
            
            # 构建请求数据 - 根据不同的 API 使用不同的格式
            if "generativelanguage.googleapis.com" in actual_base_url:
                # Google Gemini API 格式
                request_data = {
                    "contents": contents,
                    "generationConfig": {
                        "temperature": temperature,
                        "seed": seed,
                        "responseModalities": ["TEXT", "IMAGE"]
                    }
                }
            elif "aipg.work" in actual_base_url or "easyart.cc" in actual_base_url or "anthropic.com" in actual_base_url:
                # Claude/Anthropic 格式 - aipg.work 和 easyart.cc 似乎都是 Claude API 代理
                # 将 parts 转换为适合 Claude 的格式
                message_content = []
                for part in parts:
                    if "text" in part:
                        message_content.append({
                            "type": "text",
                            "text": part["text"]
                        })
                    elif "inline_data" in part:
                        # Claude 格式的图片
                        message_content.append({
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": part["inline_data"]["mime_type"],
                                "data": part["inline_data"]["data"]
                            }
                        })
                
                request_data = {
                    "model": actual_model_name,
                    "messages": [{
                        "role": "user",
                        "content": message_content
                    }],
                    "max_tokens": 1024,
                    "temperature": temperature
                }
            elif "api.openai.com" in actual_base_url:
                # OpenAI DALL-E 格式
                request_data = {
                    "model": actual_model_name or "dall-e-3",
                    "prompt": simple_prompt,
                    "n": 1,
                    "size": "1024x1024" if "Square" in aspect_ratio else "1792x1024" if "Landscape" in aspect_ratio else "1024x1792"
                }
            else:
                # 默认使用 Gemini 格式
                request_data = {
                    "contents": contents,
                    "generationConfig": {
                        "temperature": temperature,
                        "seed": seed,
                        "responseModalities": ["TEXT", "IMAGE"]
                    }
                }
            
            # 打印请求信息
            self.log(f"请求API生成图像，URL: {api_url}")
            self.log(f"模型: {actual_model_name}，种子值: {seed}, 包含参考图像数: {reference_images_count}")
            
            # 发送HTTP请求
            response = requests.post(
                api_url,
                headers=headers,
                json=request_data,
                timeout=900  # 设置900秒超时
            )
            
            # 响应处理
            self.log(f"HTTP响应状态码: {response.status_code}")
            
            if response.status_code != 200:
                error_msg = f"API请求失败，状态码: {response.status_code}"
                try:
                    error_detail = response.json()
                    error_msg += f"，错误详情: {error_detail}"
                except:
                    error_msg += f"，响应内容: {response.text[:200]}"
                self.log(error_msg)
                full_text = "## 处理日志\n" + "\n".join(self.log_messages) + "\n\n## 错误\n" + error_msg
                return (self.generate_empty_image(512, 512), full_text)
            
            # 解析响应
            try:
                response_json = response.json()
            except Exception as e:
                error_msg = f"解析JSON响应失败: {str(e)}"
                self.log(error_msg)
                full_text = "## 处理日志\n" + "\n".join(self.log_messages) + "\n\n## 错误\n" + error_msg
                return (self.generate_empty_image(512, 512), full_text)
            
            self.log("API响应接收成功，正在处理...")
            
            # 添加调试日志
            self.log(f"响应数据类型: {type(response_json)}")
            if isinstance(response_json, dict):
                self.log(f"响应字段: {list(response_json.keys())}")
            
            # 根据不同的 API 处理不同的响应格式
            if "generativelanguage.googleapis.com" in actual_base_url:
                self.log(f"generativelanguage.googleapis.com--响应内容{response_json['content']}")
                # Google Gemini API 响应格式
                if not response_json.get('candidates'):
                    self.log("API响应中没有candidates")
                    full_text = "\n".join(self.log_messages) + "\n\nAPI返回了空响应"
                    return (self.generate_empty_image(512, 512), full_text)
                
                # 遍历响应部分
                for part in response_json['candidates'][0]['content']['parts']:
                    # 检查是否为文本部分
                    if 'text' in part and part['text'] is not None:
                        text_content = part['text']
                        response_text += text_content
                        self.log(f"API返回文本: {text_content[:100]}..." if len(text_content) > 100 else text_content)
                    
                    # 检查是否为图像部分
                    elif 'inline_data' in part and part['inline_data'] is not None:
                        self.log("API返回数据解析处理")
                        try:
                            # 获取图像数据
                            inline_data = part['inline_data']
                            image_data = inline_data['data']
                            mime_type = inline_data.get('mime_type', "未知")
                            self.log(f"图像数据类型: {type(image_data)}, MIME类型: {mime_type}, 数据长度: {len(image_data) if image_data else 0}")
                            
                            # Base64解码图像数据
                            try:
                                if isinstance(image_data, str):
                                    full_text = "success"
                                    pattern = r'data:image/[^;]+;base64,([^\)]+)'
                                    matches = re.findall(pattern, image_data)
                                    if matches:
                                        base64_str = matches[0]
                                        img_tensor = f"data:image/png;base64,{base64_str}"
                                        return (img_tensor, full_text)
                                    else:
                                        print("未找到base64字符串")
                                        full_text = '未找到base64字符串'
                                        return (image_data,full_text)
                                else:
                                    # 如果已经是字节数据
                                    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
                                        tmp_file.write(image_data)
                                        filepath = tmp_file.name
                                    
                                    img_tensor = self.load_image_from_file(filepath)
                                    if img_tensor is not None:
                                        self.log(f"图像转换为张量成功, 形状: {img_tensor.shape}")
                                        full_text = "## 处理日志\n" + "\n".join(self.log_messages) + "\n\n## API返回\n" + response_text + f"\n\n## 图像路径\n{filepath}"
                                        return (img_tensor, full_text)
                            
                            except Exception as e:
                                self.log(f"图像数据处理失败: {str(e)}")
                        
                        except Exception as e:
                            self.log(f"图像处理错误: {e}")
                            traceback.print_exc()
            
            elif "aipg.work" in actual_base_url or "api.easyart.cc" in actual_base_url or "anthropic.com" in actual_base_url:
                # Claude/Anthropic API 响应格式
                full_text = ""
                self.log(f"aipg.work/Claude API--响应内容{response_json.get('content', '无content字段')}")
                if response_json.get('content'):
                    for content_item in response_json['content']:
                        self.log(f"aipg.work--响应内容-content_item-{content_item}")
                        if content_item.get('type') == 'text':
                            response_text1 = content_item.get('text', '')
                            self.log(f"before-Claude API text返回文本: {response_text1[:200]}...")
                            response_text1 = content_item.get('text', '')
                            self.log(f"before-Claude API text返回文本: {response_text1}...")
                            image_base64 = response_text1
                            if "base64" not in image_base64:
                                url2 = self.extract_image_urls(image_base64)
                                self.log(f"url21111-{url2}")
                                image_base64 = self.image_url_to_base64(url2)
                            image_base64 = self.extract_image_base64(image_base64)
                            image_data = base64.b64decode(image_base64)
                            # 直接使用字节数据初始化BytesIO，更简洁更兼容
                            buffer = BytesIO(image_data)
                            # 尝试打开图像
                            self.log(f"开始打开图片----")
                            pil_image = Image.open(buffer)
                            self.log(f"成功打开图像: {pil_image.width}x{pil_image.height}, 格式: {pil_image.format}")
                            # 确保是RGB模式
                            if pil_image.mode != 'RGB':
                                pil_image = pil_image.convert('RGB')
                            # 不再调整大小，直接使用API返回的尺寸
                            # 删除之前的尺寸调整代码块
                            # 转换为ComfyUI格式
                            img_array = np.array(pil_image).astype(np.float32) / 255.0
                            img_tensor = torch.from_numpy(img_array).unsqueeze(0)
                            self.log(f"图像转换为张量成功, 形状: {img_tensor.shape}")
                            # 合并日志和API返回文本
                            full_text = "## 处理日志\n" + "\n".join(
                                self.log_messages) + "\n\n## API返回\n" + response_text
                            return (img_tensor, full_text)
                        elif content_item.get('type') == 'image':
                            self.log(f"aipg.work--响应内容-image-{content_item}")
                            # 处理图像数据
                            if content_item.get('source'):
                                source = content_item['source']
                                if source.get('type') == 'base64':
                                    try:
                                        # 获取并清理 base64 数据
                                        base64_data = source.get('data', '')
                                        pattern = r'!\[[^\]]*\]\(([^)]+)\)'
                                        matches = re.findall(pattern, base64_data)
                                        if matches:
                                            base64_str = matches[0]
                                            img_tensor = base64_str
                                            return (img_tensor, full_text)
                                        else:
                                            print("未找到base64字符串")
                                            full_text = '未找到base64字符串'
                                            return (image_data, full_text)
                                    except Exception as e:
                                        self.log(f"处理 Claude API 图像失败: {e}")
                            self.log(f"Claude API 返回文本: {response_text[:100]}...")
                        elif content_item.get('type') == 'image':
                            self.log(f"aipg.work--响应内容-image-{content_item}")
                            # 处理图像数据
                            if content_item.get('source'):
                                source = content_item['source']
                                if source.get('type') == 'base64':
                                    try:
                                        # 获取并清理 base64 数据
                                        base64_data = source.get('data', '')
                                        pattern = r'!\[[^\]]*\]\(([^)]+)\)'
                                        matches = re.findall(pattern, base64_data)
                                        if matches:
                                            base64_str = matches[0]
                                            img_tensor = base64_str
                                            return (img_tensor, full_text)
                                        else:
                                            print("未找到base64字符串")
                                            full_text = '未找到base64字符串'
                                            return (image_data, full_text)
                                    except Exception as e:
                                        self.log(f"处理 Claude API 图像失败: {e}")
                    
                    self.log(f"Claude API 返回文本: {response_text[:100]}...")
                # 检查是否有其他格式的图像数据（针对 aipg.work 可能的特殊格式）
                elif response_json.get('images'):
                    # 可能的图像数组格式
                    images = response_json['images']
                    if isinstance(images, list) and len(images) > 0:
                        try:
                            # 获取第一张图像
                            img_data = images[0]
                            if isinstance(img_data, str):
                                filepath = self.save_base64_to_file(img_data, "aipg_output")
                                if filepath:
                                    img_tensor = self.load_image_from_file(filepath)
                                    if img_tensor is not None:
                                        self.log(f"成功处理 aipg.work 图像: {img_tensor.shape}")
                                        full_text = "## 处理日志\n" + "\n".join(self.log_messages) + f"\n\n## 图像路径\n{filepath}"
                                        return (img_tensor, full_text)
                        except Exception as e:
                            self.log(f"处理 aipg.work 图像失败: {e}")
                else:
                    self.log(f"未预期的 Claude API 响应格式: {response_json}")
                
                full_text = "## 处理日志\n" + "\n".join(self.log_messages) + "\n\n## API返回\n" + response_text
                return (self.generate_empty_image(512, 512), full_text)
            
            elif "api.openai.com" in actual_base_url:
                # OpenAI DALL-E 响应格式
                if response_json.get('data'):
                    for img_data in response_json['data']:
                        if img_data.get('url'):
                            # 下载图片
                            img_response = requests.get(img_data['url'])
                            if img_response.status_code == 200:
                                pil_image = Image.open(BytesIO(img_response.content))
                                if pil_image.mode != 'RGB':
                                    pil_image = pil_image.convert('RGB')
                                
                                img_array = np.array(pil_image).astype(np.float32) / 255.0
                                img_tensor = torch.from_numpy(img_array).unsqueeze(0)
                                
                                self.log(f"成功下载并转换 DALL-E 图像: {img_tensor.shape}")
                                full_text = "## 处理日志\n" + "\n".join(self.log_messages)
                                return (img_tensor, full_text)
                        elif img_data.get('b64_json'):
                            # Base64 格式
                            filepath = self.save_base64_to_file(img_data['b64_json'], "dalle_output")
                            if filepath:
                                img_tensor = self.load_image_from_file(filepath)
                                if img_tensor is not None:
                                    self.log(f"成功转换 DALL-E Base64 图像: {img_tensor.shape}")
                                    full_text = "## 处理日志\n" + "\n".join(self.log_messages) + f"\n\n## 图像路径\n{filepath}"
                                    return (img_tensor, full_text)
            else:
                # 未知 API 格式，尝试通用处理
                self.log(f"未知 API 响应格式，尝试通用处理")
                self.log(f"响应内容: {str(response_json)[:500]}...")
            
            # 没有找到图像数据
            if not response_text:
                response_text = "API未返回任何图像或文本"
            
            # 合并日志和API返回文本
            full_text = "## 处理日志\n" + "\n".join(self.log_messages) + "\n\n## API返回\n" + response_text
            return (self.generate_empty_image(512, 512), full_text)
        
        except Exception as e:
            error_message = f"处理过程中出错: {str(e)}"
            self.log(f"Gemini图像生成错误: {str(e)}")
            
            # 合并日志和错误信息
            full_text = "## 处理日志\n" + "\n".join(self.log_messages) + "\n\n## 错误\n" + error_message
            return (self.generate_empty_image(512, 512), full_text)

class GeminiImageToPrompt:
    """从图片或视频反推提示词的节点"""
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {"default": "", "multiline": False, "placeholder": "Enter your API key"}),
                "base_url": ([
                    "https://api.easyart.cc"
                ], {"default": "https://api.easyart.cc"}),
                "model_name": ([
                    "gemini-3-pro-image-preview",
                    "gemini-3-pro-image-preview-2k",
                    "gemini-3-pro-image-preview-4k",
                    "自定义输入 (Custom Input)"
                ], {"default": "gemini-3-pro-image-preview"}),
                "custom_model_name": ("STRING", {"default": "", "multiline": False, "placeholder": "输入自定义模型名称"}),
                "role": ("STRING", {"multiline": True, "default": "You are a helpful assistant"}),
                "prompt": ("STRING", {"multiline": True, "default": "describe the image"}),
                "temperature": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0, "step": 0.1}),
                "seed": ("INT", {"default": 100, "min": -1, "max": 2147483647}),
                "生成后控制": ([
                    "固定 (Fixed)",
                    "增量 (Increment)",
                    "递减 (Decrement)",
                    "随机化 (Randomize)"
                ], {"default": "固定 (Fixed)"}),
            },
            "optional": {
                "ref_image": ("IMAGE",),
                "video": ("VIDEO",),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("prompt", "API Respond")
    FUNCTION = "image_to_prompt"
    CATEGORY = "Google-Gemini"
    
    def __init__(self):
        """初始化日志系统和API密钥存储"""
        self.log_messages = []
        self.node_dir = os.path.dirname(os.path.abspath(__file__))
        self.key_file = os.path.join(self.node_dir, "gemini_api_key.txt")
        self.url_file = os.path.join(self.node_dir, "gemini_base_url.txt")
        self.model_file = os.path.join(self.node_dir, "gemini_model_name.txt")
        self.seed_file = os.path.join(self.node_dir, "gemini_seed.txt")
    
    def log(self, message):
        """全局日志函数"""
        if hasattr(self, 'log_messages'):
            self.log_messages.append(message)
        # 添加控制台输出以便调试
        print(f"[GeminiImageToPrompt] {message}")
        return message
    
    def get_api_key(self, user_input_key):
        """获取API密钥，优先使用用户输入的密钥"""
        # 如果用户输入了有效的密钥，使用并保存
        if user_input_key and len(user_input_key) > 10:
            self.log("使用用户输入的API密钥")
            # 显示部分密钥用于调试（前10个字符 + ... + 后4个字符）
            masked_key = f"{user_input_key[:10]}...{user_input_key[-4:]}" if len(user_input_key) > 14 else user_input_key[:10] + "..."
            self.log(f"API密钥: {masked_key}")
            try:
                with open(self.key_file, "w") as f:
                    f.write(user_input_key)
                self.log("已保存API密钥到节点目录")
            except Exception as e:
                self.log(f"保存API密钥失败: {e}")
            return user_input_key
            
        # 如果用户没有输入，尝试从文件读取
        if os.path.exists(self.key_file):
            try:
                with open(self.key_file, "r") as f:
                    saved_key = f.read().strip()
                if saved_key and len(saved_key) > 10:
                    self.log("使用已保存的API密钥")
                    masked_key = f"{saved_key[:10]}...{saved_key[-4:]}" if len(saved_key) > 14 else saved_key[:10] + "..."
                    self.log(f"API密钥: {masked_key}")
                    return saved_key
            except Exception as e:
                self.log(f"读取保存的API密钥失败: {e}")
                
        # 如果都没有，返回空字符串
        self.log("警告: 未提供有效的API密钥")
        return ""
    
    def tensor2pil(self, image: torch.Tensor) -> List[Image.Image]:
        """Convert tensor to PIL image(s)"""
        batch_count = image.size(0) if len(image.shape) > 3 else 1
        if batch_count > 1:
            out = []
            for i in range(batch_count):
                out.extend(self.tensor2pil(image[i]))
            return out

        numpy_image = np.clip(255.0 * image.cpu().numpy().squeeze(), 0, 255).astype(np.uint8)
        return [Image.fromarray(numpy_image)]
    
    def get_seed(self, user_seed, control_mode):
        """根据生成后控制模式获取种子值"""
        if "随机化" in control_mode or "Randomize" in control_mode:
            import random
            seed = random.randint(0, 2147483647)
            self.log(f"随机化模式: 生成随机种子值 {seed}")
            return seed
        
        # 读取当前保存的种子值
        current_seed = user_seed
        if os.path.exists(self.seed_file):
            try:
                with open(self.seed_file, "r") as f:
                    saved_seed = f.read().strip()
                    if saved_seed:
                        current_seed = int(saved_seed)
            except Exception as e:
                self.log(f"读取保存的种子值失败: {e}")
        
        if "固定" in control_mode or "Fixed" in control_mode:
            seed = user_seed
            self.log(f"固定模式: 使用指定种子值 {seed}")
        elif "增量" in control_mode or "Increment" in control_mode:
            seed = current_seed + 1
            self.log(f"增量模式: {current_seed} -> {seed}")
        elif "递减" in control_mode or "Decrement" in control_mode:
            seed = max(0, current_seed - 1)
            self.log(f"递减模式: {current_seed} -> {seed}")
        else:
            seed = user_seed
            self.log(f"使用指定种子值 {seed}")
        
        # 保存新的种子值
        try:
            with open(self.seed_file, "w") as f:
                f.write(str(seed))
        except Exception as e:
            self.log(f"保存种子值失败: {e}")
        
        return seed
    
    def _get_video_file_path(self, video):
        """
        Try to extract a filesystem path from a ComfyUI VIDEO object.
        Returns None if it cannot be resolved.
        """
        # VideoFromFile type (private attribute)
        if hasattr(video, "_VideoFromFile__file"):
            path = getattr(video, "_VideoFromFile__file", None)
            if isinstance(path, str) and os.path.exists(path):
                return path

        # Stream-like sources
        if hasattr(video, "get_stream_source"):
            try:
                stream_source = video.get_stream_source()
                if isinstance(stream_source, str) and os.path.exists(stream_source):
                    return stream_source
            except Exception:
                pass

        # Common attributes
        for attr in ("path", "file"):
            if hasattr(video, attr):
                path = getattr(video, attr, None)
                if isinstance(path, str) and os.path.exists(path):
                    return path

        return None

    def encode_video_b64(self, video):
        """
        Encode ComfyUI VIDEO object to base64 MP4 bytes with compression.
        Apply ffmpeg compression to reduce base64 size.
        """
        video_path = self._get_video_file_path(video)
        temp_original = None
        
        # If no path, save to temp file first
        if not video_path:
            if hasattr(video, "save_to"):
                temp_original = f"temp_video_original_{time.time()}.mp4"
                try:
                    video.save_to(temp_original)
                    video_path = temp_original
                except Exception as e:
                    self.log(f"Error saving video: {str(e)}")
                    raise ValueError(f"Unable to save video: {str(e)}")
            else:
                raise ValueError(f"Unable to read video data from object type: {type(video)}")
        
        # Get original video info
        try:
            probe_cmd = [
                'ffprobe', '-v', 'error',
                '-select_streams', 'v:0',
                '-show_entries', 'stream=width,height,duration',
                '-of', 'json',
                video_path
            ]
            probe_result = subprocess.run(probe_cmd, capture_output=True, text=True)
            if probe_result.returncode == 0:
                probe_data = json.loads(probe_result.stdout)
                if 'streams' in probe_data and len(probe_data['streams']) > 0:
                    stream = probe_data['streams'][0]
                    width = stream.get('width', 0)
                    height = stream.get('height', 0)
                    duration = float(stream.get('duration', 0))
                    self.log(f"Original video: {width}x{height}, {duration:.1f}s")
        except Exception as e:
            self.log(f"Could not probe video: {e}")
        
        # Get original file size
        try:
            original_size_mb = os.path.getsize(video_path) / (1024 * 1024)
            self.log(f"Original video file size: {original_size_mb:.2f}MB")
        except:
            original_size_mb = 0
        
        # Compress video using ffmpeg
        compressed_path = f"temp_video_compressed_{time.time()}.mp4"
        
        try:
            # Compression strategy:
            # 1. Extract only first 5 seconds (sufficient for analysis)
            # 2. Limit resolution to 720p max (1280x720)
            # 3. Lower bitrate to 400k
            # 4. Reduce frame rate to 10fps
            # 5. Use fast encoding preset
            compress_cmd = [
                'ffmpeg', '-i', video_path,
                '-t', '5',  # Only first 5 seconds
                '-vf', 'scale=\'min(1280,iw)\':-2',  # Max width 1280, keep aspect ratio
                '-c:v', 'libx264',
                '-preset', 'fast',
                '-crf', '30',  # Higher CRF = more compression
                '-b:v', '400k',  # Limit video bitrate
                '-maxrate', '400k',
                '-bufsize', '800k',
                '-r', '10',  # 10 fps (reduced for smaller size)
                '-an',  # Remove audio to save size
                '-y',  # Overwrite output
                compressed_path
            ]
            
            self.log(f"Compressing video (first 5s only) with ffmpeg...")
            result = subprocess.run(compress_cmd, capture_output=True, text=True, timeout=60)
            
            if result.returncode != 0:
                self.log(f"FFmpeg compression failed: {result.stderr}")
                # Fallback: use original video
                final_path = video_path
            else:
                compressed_size_mb = os.path.getsize(compressed_path) / (1024 * 1024)
                self.log(f"Compressed video size: {compressed_size_mb:.2f}MB (reduced {((original_size_mb - compressed_size_mb) / original_size_mb * 100):.1f}%)")
                final_path = compressed_path
                
        except FileNotFoundError:
            self.log(f"Warning: ffmpeg not found, using original video without compression")
            final_path = video_path
        except subprocess.TimeoutExpired:
            self.log(f"Warning: ffmpeg timeout, using original video")
            final_path = video_path
        except Exception as e:
            self.log(f"Warning: compression failed ({str(e)}), using original video")
            final_path = video_path
        
        # Read and encode to base64
        try:
            with open(final_path, "rb") as f:
                video_bytes = f.read()
                base64_data = base64.b64encode(video_bytes).decode("utf-8")
                
            base64_size_mb = len(base64_data) / (1024 * 1024)
            self.log(f"Final video base64 size: {base64_size_mb:.2f}MB")
            
            if base64_size_mb > 10.0:
                self.log(f"Warning: Base64 size is very large ({base64_size_mb:.2f}MB), may cause API issues")
            
            return base64_data
            
        finally:
            # Cleanup temp files
            try:
                if temp_original and os.path.exists(temp_original):
                    os.remove(temp_original)
                if os.path.exists(compressed_path):
                    os.remove(compressed_path)
            except Exception:
                pass

    def image_to_prompt(self, api_key, base_url, model_name, custom_model_name, role, prompt, temperature, seed, 生成后控制, ref_image=None, video=None):
        """从图片或视频反推提示词"""
        response_text = ""
        self.log_messages = []
        
        try:
            # 获取API密钥
            actual_api_key = self.get_api_key(api_key)
            actual_base_url = base_url.rstrip('/')
            
            # 处理模型名称：如果选择了"自定义输入"，使用 custom_model_name；否则使用选择的预设值
            if model_name == "自定义输入 (Custom Input)":
                actual_model_name = custom_model_name.strip() if custom_model_name and custom_model_name.strip() else "gemini-3-pro-image-preview"
                if not actual_model_name or actual_model_name == "":
                    actual_model_name = "gemini-3-pro-image-preview"
                    self.log("警告: 自定义模型名称为空，使用默认值")
            else:
                actual_model_name = model_name if model_name else "gemini-3-pro-image-preview"
            
            # 处理温度值：如果没有手动输入，使用默认值 0.6
            actual_temperature = temperature if temperature is not None else 0.6
            
            # 处理种子值：如果没有手动输入，使用默认值 100
            actual_seed_input = seed if seed is not None else 100
            actual_seed = self.get_seed(actual_seed_input, 生成后控制)
            
            self.log(f"最终配置 - URL: {actual_base_url}, 模型: {actual_model_name}, 温度: {actual_temperature}, 种子值: {actual_seed}")
            
            if not actual_api_key:
                error_message = "错误: 未提供有效的API密钥。请在节点中输入API密钥或确保已保存密钥。"
                self.log(error_message)
                full_text = "## 错误\n" + error_message
                return ("", full_text)
            
            # Priority: video > image > text (align with Comfly_LLm_API behavior)
            # 使用用户输入的 role 和 prompt
            user_prompt = prompt.strip() if prompt and prompt.strip() else "describe the image"
            
            # 处理视频输入（优先级最高）
            if video is not None:
                try:
                    self.log(f"Processing video input...")
                    base64_video = self.encode_video_b64(video)
                    
                    # Log base64 info (truncated)
                    base64_preview = base64_video[:100] + f"...[total {len(base64_video)} chars]"
                    self.log(f"Video base64 preview: {base64_preview}")
                    self.log(f"Sending video to model: {actual_model_name}")
                    
                    # 构建消息内容 - 使用 OpenAI 兼容格式
                    message_content = [
                        {
                            "type": "text",
                            "text": f"{user_prompt}"
                        },
                        {
                            "type": "video_url",
                            "video_url": {
                                "url": f"data:video/mp4;base64,{base64_video}"
                            }
                        },
                    ]
                    
                    messages = [
                        {'role': 'system', 'content': f'{role}'},
                        {'role': 'user', 'content': message_content},
                    ]
                    
                except Exception as e:
                    error_msg = f"Error encoding video: {str(e)}"
                    self.log(error_msg)
                    import traceback
                    traceback.print_exc()
                    full_text = "## 处理日志\n" + "\n".join(self.log_messages) + "\n\n## 错误\n" + error_msg
                    return ("", full_text)
            
            # 处理图片输入
            elif ref_image is not None:
                try:
                    self.log(f"Processing image input...")
                    pil_image = self.tensor2pil(ref_image)[0]
                    img_byte_arr = BytesIO()
                    pil_image.save(img_byte_arr, format='PNG')
                    img_byte_arr.seek(0)
                    image_bytes = img_byte_arr.read()
                    image_base64 = base64.b64encode(image_bytes).decode('utf-8')
                    
                    self.log(f"Image base64 size: {len(image_base64) / (1024*1024):.2f}MB")
                    
                    # 构建消息内容 - 使用 OpenAI 兼容格式
                    message_content = [
                        {
                            "type": "text",
                            "text": f"{user_prompt}"
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_base64}"
                            }
                        },
                    ]
                    
                    messages = [
                        {'role': 'system', 'content': f'{role}'},
                        {'role': 'user', 'content': message_content},
                    ]
                    
                except Exception as img_error:
                    error_msg = f"Error encoding image: {str(img_error)}"
                    self.log(error_msg)
                    full_text = "## 处理日志\n" + "\n".join(self.log_messages) + "\n\n## 错误\n" + error_msg
                    return ("", full_text)
            
            # 纯文本输入
            else:
                messages = [
                    {'role': 'system', 'content': f'{role}'},
                    {'role': 'user', 'content': f'{user_prompt}'},
                ]
            
            # 构建API URL - 使用 OpenAI 兼容格式（参考 Comfly_LLm_API）
            if "aipg.work" in actual_base_url or "api.easyart.cc" in actual_base_url:
                # 使用 OpenAI 兼容的 chat/completions 接口
                api_url = f"{actual_base_url}/v1/chat/completions"
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {actual_api_key}"
                }
                
                # aipg.work 和 api.easyart.cc 底层都使用 Gemini API，不支持 system role
                # 需要将 system role 的内容合并到 user message 中
                processed_messages = []
                system_content = None
                
                for msg in messages:
                    if msg['role'] == 'system':
                        # aipg.work 和 api.easyart.cc 都不支持 system role，保存内容以便合并
                        system_content = msg['content']
                    elif msg['role'] == 'user':
                        # 如果有 system content，将其合并到 user message 的开头
                        if system_content:
                            if isinstance(msg['content'], str):
                                # 纯文本：将 system content 添加到开头
                                msg['content'] = f"{system_content}\n\n{msg['content']}"
                            elif isinstance(msg['content'], list):
                                # 多模态：将 system content 作为第一个 text item
                                text_items = [item for item in msg['content'] if item.get('type') == 'text']
                                other_items = [item for item in msg['content'] if item.get('type') != 'text']
                                if text_items:
                                    # 合并到第一个 text item
                                    text_items[0]['text'] = f"{system_content}\n\n{text_items[0]['text']}"
                                    msg['content'] = text_items + other_items
                                else:
                                    # 如果没有 text item，添加一个
                                    msg['content'] = [{"type": "text", "text": system_content}] + msg['content']
                        processed_messages.append(msg)
                
                # 构建请求数据 - OpenAI 兼容格式
                request_data = {
                    "model": actual_model_name,
                    "messages": processed_messages,
                    "temperature": actual_temperature,
                    "max_tokens": 2048
                }
                
                # 只有当 seed 是有效值（非负数）时才添加 seed 参数
                # api.easyart.cc 底层使用 Gemini API，不支持负数的 seed
                if actual_seed is not None and actual_seed >= 0:
                    request_data["seed"] = actual_seed
                else:
                    self.log(f"跳过 seed 参数（值为 {actual_seed}，API 不支持负数 seed）")
            else:
                # 默认使用 Gemini API 格式
                api_url = f"{actual_base_url}/v1beta/{actual_model_name}:generateContent"
                headers = {
                    "Content-Type": "application/json",
                    "x-goog-api-key": actual_api_key
                }
                
                # 将 messages 转换为 Gemini 格式
                contents = []
                parts = []
                
                for msg in messages:
                    if msg['role'] == 'system':
                        # Gemini API 不支持 system role，可以忽略或添加到第一个 user message
                        continue
                    elif msg['role'] == 'user':
                        if isinstance(msg['content'], str):
                            parts.append({"text": msg['content']})
                        elif isinstance(msg['content'], list):
                            for item in msg['content']:
                                if item.get('type') == 'text':
                                    parts.append({"text": item['text']})
                                elif item.get('type') == 'image_url':
                                    # 提取 base64 数据
                                    url = item['image_url']['url']
                                    if url.startswith('data:'):
                                        mime_type, base64_data = url.split(',', 1)
                                        mime_type = mime_type.split(';')[0].split(':')[1]
                                        parts.append({
                                            "inline_data": {
                                                "mime_type": mime_type,
                                                "data": base64_data
                                            }
                                        })
                                elif item.get('type') == 'video_url':
                                    # 提取 base64 数据
                                    url = item['video_url']['url']
                                    if url.startswith('data:'):
                                        mime_type, base64_data = url.split(',', 1)
                                        mime_type = mime_type.split(';')[0].split(':')[1]
                                        parts.append({
                                            "inline_data": {
                                                "mime_type": mime_type,
                                                "data": base64_data
                                            }
                                        })
                
                contents = [{
                    "role": "user",
                    "parts": parts
                }]
                
                # 构建 generationConfig，只有当 seed 是有效值（非负数）时才添加 seed
                generation_config = {
                    "temperature": actual_temperature,
                    "maxOutputTokens": 2048
                }
                
                if actual_seed is not None and actual_seed >= 0:
                    generation_config["seed"] = actual_seed
                else:
                    self.log(f"跳过 seed 参数（值为 {actual_seed}，Gemini API 不支持负数 seed）")
                
                request_data = {
                    "contents": contents,
                    "generationConfig": generation_config
                }
            
            input_type = "视频" if video is not None else ("图片" if ref_image is not None else "文本")
            self.log(f"请求API分析{input_type}，URL: {api_url}")
            
            # 发送HTTP请求 - 使用 json 参数让 requests 自动处理编码
            # 使用 json 参数可以自动处理 UTF-8 编码，避免 latin-1 编码错误
            try:
                response = requests.post(
                    api_url,
                    headers=headers,
                    json=request_data,  # 使用 json 参数而不是 data，自动处理编码
                    timeout=120
                )
            except Exception as e:
                # 如果使用 json 参数仍然失败，尝试手动编码
                self.log(f"使用 json 参数失败，尝试手动编码: {str(e)}")
                import json
                try:
                    json_data = json.dumps(request_data, ensure_ascii=False)
                    # 明确指定 Content-Type 为 UTF-8
                    headers_with_charset = headers.copy()
                    headers_with_charset["Content-Type"] = "application/json; charset=utf-8"
                    response = requests.post(
                        api_url,
                        headers=headers_with_charset,
                        data=json_data.encode('utf-8'),
                        timeout=120
                    )
                except UnicodeEncodeError as encode_error:
                    # 如果仍然有编码问题，使用 ensure_ascii=True 转义非 ASCII 字符
                    self.log(f"UTF-8 编码失败，尝试 ASCII 转义: {str(encode_error)}")
                    json_data = json.dumps(request_data, ensure_ascii=True)
                    headers_with_charset = headers.copy()
                    headers_with_charset["Content-Type"] = "application/json; charset=utf-8"
                    response = requests.post(
                        api_url,
                        headers=headers_with_charset,
                        data=json_data.encode('utf-8'),
                        timeout=120
                    )
            
            self.log(f"HTTP响应状态码: {response.status_code}")
            
            if response.status_code != 200:
                error_msg = f"API请求失败，状态码: {response.status_code}"
                try:
                    error_detail = response.json()
                    error_msg += f"，错误详情: {error_detail}"
                    
                    # 针对 401 错误提供更详细的提示
                    if response.status_code == 401:
                        error_msg += "\n\n## 401 错误可能的原因："
                        error_msg += "\n1. API密钥无效或已过期"
                        error_msg += "\n2. API密钥与 base_url 不匹配"
                        error_msg += f"\n3. 当前使用的 base_url: {actual_base_url}"
                        # 显示部分密钥用于调试
                        masked_key = f"{actual_api_key[:10]}...{actual_api_key[-4:]}" if len(actual_api_key) > 14 else actual_api_key[:10] + "..."
                        error_msg += f"\n4. 当前使用的API密钥: {masked_key}"
                        error_msg += "\n\n## 解决方案："
                        error_msg += "\n1. 检查API密钥是否正确"
                        error_msg += "\n2. 确认API密钥是否已过期"
                        error_msg += "\n3. 确认API密钥是否与 base_url 匹配"
                        error_msg += "\n4. 尝试在节点中重新输入API密钥"
                except:
                    error_msg += f"，响应内容: {response.text[:200]}"
                    if response.status_code == 401:
                        error_msg += "\n\n## 401 未授权错误：API密钥可能无效或已过期"
                self.log(error_msg)
                full_text = "## 处理日志\n" + "\n".join(self.log_messages) + "\n\n## 错误\n" + error_msg
                return ("", full_text)
            
            # 解析响应
            try:
                response_json = response.json()
            except Exception as e:
                error_msg = f"解析JSON响应失败: {str(e)}"
                self.log(error_msg)
                full_text = "## 处理日志\n" + "\n".join(self.log_messages) + "\n\n## 错误\n" + error_msg
                return ("", full_text)
            
            self.log("API响应接收成功，正在处理...")
            
            # 添加调试输出：打印响应结构
            self.log(f"响应JSON结构: {list(response_json.keys()) if isinstance(response_json, dict) else type(response_json)}")
            if isinstance(response_json, dict):
                # 打印前500个字符的响应内容用于调试
                import json
                response_str = json.dumps(response_json, ensure_ascii=False, indent=2)
                self.log(f"完整响应内容（前500字符）: {response_str[:500]}")
            
            # 提取文本响应 - 使用 OpenAI 兼容格式解析（参考 Comfly_LLm_API）
            if "aipg.work" in actual_base_url or "api.easyart.cc" in actual_base_url:
                # OpenAI 兼容格式解析
                if response_json.get('choices') and len(response_json['choices']) > 0:
                    message = response_json['choices'][0].get('message', {})
                    if message.get('content'):
                        response_text = message['content']
                        self.log(f"API返回文本: {response_text[:200]}..." if len(response_text) > 200 else response_text)
                elif response_json.get('content'):
                    # 兼容其他格式
                    content_data = response_json['content']
                    if isinstance(content_data, list):
                        for item in content_data:
                            if isinstance(item, dict) and item.get('type') == 'text':
                                response_text += item.get('text', '')
                    elif isinstance(content_data, str):
                        response_text = content_data
                else:
                    self.log(f"警告: 未找到预期的响应字段。可用字段: {list(response_json.keys())}")
            
            elif "generativelanguage.googleapis.com" in actual_base_url:
                if not response_json.get('candidates'):
                    self.log("API响应中没有candidates")
                    full_text = "\n".join(self.log_messages) + "\n\nAPI返回了空响应"
                    return ("", full_text)
                
                for part in response_json['candidates'][0]['content']['parts']:
                    if 'text' in part and part['text'] is not None:
                        response_text += part['text']
                        self.log(f"API返回文本: {response_text[:100]}..." if len(response_text) > 100 else response_text)
            
            elif "anthropic.com" in actual_base_url:
                # Anthropic/Claude 格式解析
                content_data = None
                
                if response_json.get('content'):
                    content_data = response_json['content']
                elif response_json.get('choices'):
                    if len(response_json['choices']) > 0:
                        message = response_json['choices'][0].get('message', {})
                        if message.get('content'):
                            if isinstance(message['content'], str):
                                response_text = message['content']
                            else:
                                content_data = message.get('content', [])
                
                if content_data:
                    if isinstance(content_data, list):
                        for content_item in content_data:
                            if isinstance(content_item, dict) and content_item.get('type') == 'text':
                                text_content = content_item.get('text', '')
                                # 移除可能的图片链接
                                if '![image]' in text_content or 'data:image' in text_content:
                                    text_content = re.sub(r'!\[.*?\]\([^\)]+\)', '', text_content)
                                    text_content = re.sub(r'data:image/[^;]+;base64,[^\)]+', '', text_content)
                                response_text += text_content.strip()
                    elif isinstance(content_data, str):
                        response_text = content_data
            
            if not response_text or response_text.strip() == "":
                response_text = "API未返回任何文本描述"
                self.log("警告: 未能从API响应中提取到文本描述")
            
            # 合并日志和API返回文本
            full_text = "## 处理日志\n" + "\n".join(self.log_messages) + "\n\n## 生成的提示词\n" + response_text
            
            return (response_text, full_text)
        
        except Exception as e:
            error_message = f"处理过程中出错: {str(e)}"
            self.log(f"图片转提示词错误: {str(e)}")
            
            full_text = "## 处理日志\n" + "\n".join(self.log_messages) + "\n\n## 错误\n" + error_message
            return ("", full_text)

# 注册节点
NODE_CLASS_MAPPINGS = {
    "Google-Gemini": GeminiImageGenerator,
    "Gemini-Image-To-Prompt": GeminiImageToPrompt
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Google-Gemini": "双子座3.0图像",
    "Gemini-Image-To-Prompt": "双子座图片提示"
} 
