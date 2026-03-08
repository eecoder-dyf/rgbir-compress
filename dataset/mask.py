import cv2
import numpy as np
import xml.etree.ElementTree as ET
import os

def create_mask_from_boxes(xml_path: str, target_class: str, output_path: str):
    """
    解析 XML 文件，将所有指定类别的 bounding box 合并成一个二值掩码。

    :param xml_path: XML 标注文件的路径。
    :param target_class: 需要生成掩码的目标类别名称 (例如 'person')。
    :param output_path: 生成的掩码图片的保存路径。
    """
    try:
        # 1. 解析 XML 文件
        tree = ET.parse(xml_path)
        root = tree.getroot()

        # 2. 获取图片尺寸
        size = root.find('size')
        img_width = int(size.find('width').text)
        img_height = int(size.find('height').text)

        # 3. 创建一个与原图同样大小的全黑掩码
        # 'np.zeros' 创建一个所有元素都为0的数组
        # 'dtype=np.uint8' 表示数据类型为8位无符号整数 (0-255)
        mask = np.zeros((img_height, img_width), dtype=np.uint8)

        # 4. 查找所有目标对象并筛选指定类别
        found_objects = False
        for obj in root.findall('object'):
            name = obj.find('name').text
            
            # 忽略大小写进行比较
            if name.lower() == target_class.lower():
                found_objects = True
                bndbox = obj.find('bndbox')
                
                # 提取坐标
                xmin = int(bndbox.find('xmin').text)
                ymin = int(bndbox.find('ymin').text)
                xmax = int(bndbox.find('xmax').text)
                ymax = int(bndbox.find('ymax').text)

                # 5. 在掩码上将边界框区域涂成白色 (255)
                # mask[ymin:ymax, xmin:xmax] 使用 NumPy 切片选中矩形区域
                # 将这个区域的所有像素值设置为 255
                mask[ymin:ymax, xmin:xmax] = 255
        
        if not found_objects:
            print(f"警告: 在文件 {xml_path} 中未找到类别为 '{target_class}' 的目标。")
        
        # 6. 保存掩码图片
        cv2.imwrite(output_path, mask)
        print(f"掩码已成功生成并保存至: {output_path}")

    except FileNotFoundError:
        print(f"错误: XML 文件未找到 at {xml_path}")
    except Exception as e:
        print(f"处理文件 {xml_path} 时发生错误: {e}")


# --- 使用示例 ---
if __name__ == '__main__':
    # 定义文件路径
    image_dir = 'infrared/test'
    xml_dir = 'Annotations'
    output_dir = 'mask/test'

    TARGET_CLASS_NAME = 'person' 

    # 创建输出文件夹
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    image_list = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'))])
    for i in image_list:
        # image_filename = '00000.png'
        image_filename = i
        base_filename = os.path.splitext(image_filename)[0]

        img_path = os.path.join(image_dir, image_filename)
        xml_path = os.path.join(xml_dir, f'{base_filename}.xml')
        out_path = os.path.join(output_dir, f'{base_filename}.png')

        create_mask_from_boxes(xml_path, TARGET_CLASS_NAME, out_path)