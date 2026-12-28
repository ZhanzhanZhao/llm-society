import os

# ---------------------------------
# 配置：要忽略的目录和文件
#
# 你可以在这里添加任何不想看到的目录或文件名
# ---------------------------------
IGNORE_LIST = {
    '__pycache__',
    '.git',  # Git 仓库数据
    '.idea',  # PyCharm/IntelliJ 配置
    '.vscode',  # VS Code 配置
    '.venv',  # 虚拟环境
    'venv',  # 虚拟环境
    'ENV',  # 虚拟环境
    '.pytest_cache',
    '.mypy_cache',
    'build',
    'dist',
    '.DS_Store',  # macOS
    'node_modules'  # Node.js
    # e.g., '*.pyc', '*.tmp' (这需要更复杂的 fnmatch，暂保持简单)
}


def print_project_tree(start_dir, prefix='', ignore_set=None):
    """
    递归地打印目录结构。

    :param start_dir: 开始遍历的目录
    :param prefix: 用于排版的树状前缀
    :param ignore_set: 要忽略的文件/目录名集合
    """
    if ignore_set is None:
        ignore_set = IGNORE_LIST

    try:
        # 获取所有条目，并过滤掉要忽略的
        items = [item for item in os.listdir(start_dir) if item not in ignore_set]
        items.sort()  # 按字母顺序排序
    except PermissionError:
        print(f"{prefix}|-- [错误: 权限不足]")
        return
    except FileNotFoundError:
        print(f"{prefix}|-- [错误: 目录不存在]")
        return

    # 使用 enumerate 来方便地检查是否是最后一个条目
    for i, item in enumerate(items):
        path = os.path.join(start_dir, item)
        is_last = (i == len(items) - 1)

        # 最后一个条目使用 '└' (L型)，其他的用 '|' (竖线)
        connector = '└-- ' if is_last else '|-- '

        print(f"{prefix}{connector}{item}")

        # 如果是目录，则递归进入
        if os.path.isdir(path):
            # 最后一个条目的子项前缀用 '    ' (空格)
            # 其他条目的子项前缀用 '|   ' (竖线和空格)
            new_prefix = prefix + ('    ' if is_last else '|   ')
            print_project_tree(path, new_prefix, ignore_set)


# ---------------------------------
# 主程序
# ---------------------------------
if __name__ == "__main__":
    # 从当前目录 ('.') 开始
    start_path = '.'

    # 打印根目录名称
    # os.path.abspath(start_path) 会显示绝对路径
    # os.path.basename(os.getcwd()) 只显示当前文件夹名
    root_name = os.path.basename(os.path.abspath(start_path))
    print(f"{root_name}/")

    # 调用函数开始打印
    print_project_tree(start_path)