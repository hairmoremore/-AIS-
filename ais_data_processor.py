import pandas as pd
import numpy as np
import os
import shutil
import logging
import sys
import platform
import datetime
from tqdm import tqdm # 用于显示进度条

# --- 定义报告模板 ---
REPORT_TEMPLATE = """
# {report_date} {report_time} - 数据清洗实验报告

## 目的
对船舶轨迹数据进行初步清洗，包括数据变换，处理缺失值和异常值，生成可用于后续模型训练的干净数据集。

## 使用数据
- 原始数据文件: `{input_file_name}`
- 原始数据路径: `{input_file_path}`
- 元数据参考: `{metadata_path}`

## 输出数据
- 清洗后数据文件: `{output_file_name}`
- 清洗后数据路径: `{output_file_path}`

## 环境
- Python 版本: {python_version}
- pandas 版本: {pandas_version}
- scikit-learn 版本: {sklearn_version} (如果未使用，则显示N/A)
- OS: {os_info}

## 实验步骤 (详细日志)
{detailed_logs}

## 结果与观察
{results_summary}

## 下一步计划
- 编写脚本进行特征工程，包括分类变量独热编码和数值变量标准化。
- 尝试构建第一个基准模型（如逻辑回归、决策树等）。
- 对生成的mmsi_mark进行验证，检查轨迹分段的合理性。
"""
# --- 报告模板结束 ---


class AISDataProcessor:
    def __init__(self):
        """
        初始化数据处理器，设置输入输出文件夹和日志记录。
        """
        self.input_dir = "00_Data/Raw"  # 根据你的文件夹结构调整
        self.output_dir = "01_Data/Cleaned" # 清洗后的数据
        self.report_dir = "06_Docs/Research_Logs" # 实验报告存放目录
        self.metadata_path = "00_Data/Metadata/data_dictionary.xlsx" # 元数据文件路径

        # 新增删除的列，包括你之前提到的ext
        self.columns_to_drop = ["ymxy", "data_source", "data_supplier", "extend", "power", "target_type", "ext"]

        # 确保目录存在
        self._ensure_directories_exist()

        # 初始化一个通用的logger，用于整个处理过程的宏观日志
        self.main_logger = self._setup_main_logger()

    def _ensure_directories_exist(self):
        """确保所有输出和报告目录存在"""
        os.makedirs(self.input_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.report_dir, exist_ok=True)

    def _setup_main_logger(self):
        """配置主日志记录器"""
        main_logger = logging.getLogger('AISProcessorMain')
        main_logger.setLevel(logging.INFO)
        if not main_logger.handlers: # 避免重复添加handler
            handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            main_logger.addHandler(handler)
        return main_logger

    def _setup_file_logger(self, log_filename):
        """
        为每个文件的处理过程设置独立的日志记录器，日志同时输出到控制台和文件。
        """
        logger = logging.getLogger(log_filename)
        logger.setLevel(logging.INFO)
        # 避免重复添加handler
        if logger.handlers:
            for handler in logger.handlers[:]: # 遍历副本以安全删除
                logger.removeHandler(handler)

        # 控制台输出
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(logging.Formatter('%(levelname)s - %(message)s'))
        logger.addHandler(console_handler)

        # 文件输出
        file_handler = logging.FileHandler(os.path.join(self.report_dir, log_filename), encoding='utf-8')
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        logger.addHandler(file_handler)

        self.logger = logger # 将当前文件处理器绑定到实例属性，供处理方法使用

    def _get_env_info(self):
        """获取并返回当前Python环境和库的版本信息"""
        python_version = platform.python_version()
        pandas_version = pd.__version__
        sklearn_version = "N/A"
        try:
            import sklearn
            sklearn_version = sklearn.__version__
        except ImportError:
            pass # scikit-learn可能没有被所有项目使用

        os_info = platform.system() + " " + platform.release()
        return python_version, pandas_version, sklearn_version, os_info

    def load_file(self, filename):
        """通用文件读取函数，支持CSV和Excel格式"""
        self.logger.info(f"开始加载文件: {filename}")
        try:
            file_path = os.path.join(self.input_dir, filename)

            # 根据文件扩展名选择读取方法
            if filename.endswith('.csv'):
                df = pd.read_csv(file_path)
            elif filename.endswith('.xlsx'):
                df = pd.read_excel(file_path, engine='openpyxl')
            elif filename.endswith('.xls'):
                df = pd.read_excel(file_path, engine='xlrd')
            else:
                self.logger.warning(f"不支持的文件格式: {filename}。跳过。")
                return None

            self.logger.info(f"成功加载数据: {filename}, 初始共 {len(df)} 行, {len(df.columns)} 列。")
            self.logger.info(f"原始数据列名: {list(df.columns)}")
            return df
        except FileNotFoundError:
            self.logger.error(f"文件 {file_path} 未找到。")
            return None
        except Exception as e:
            self.logger.error(f"加载文件 {filename} 失败: {e}")
            return None

    def save_data(self, df, output_filename_base):
        """将处理后的数据保存到CSV文件"""
        output_filename = os.path.splitext(output_filename_base)[0] + '.csv'
        file_path = os.path.join(self.output_dir, output_filename)
        try:
            df.to_csv(file_path, index=False)
            self.logger.info(f"成功保存处理后的数据到: {file_path}, 共 {len(df)} 行, {len(df.columns)} 列。")
            return file_path
        except Exception as e:
            self.logger.error(f"保存数据 {output_filename} 失败: {e}")
            return None

    def drop_unnecessary_columns(self, df):
        """删除不需要的列"""
        self.logger.info("开始删除不需要的列...")
        initial_columns = set(df.columns)
        columns_to_drop_exist = [col for col in self.columns_to_drop if col in df.columns]
        if columns_to_drop_exist:
            df = df.drop(columns=columns_to_drop_exist)
            self.logger.info(f"已删除列: {', '.join(columns_to_drop_exist)}")
            self.logger.info(f"删除后数据剩余 {len(df.columns)} 列。")
        else:
            self.logger.info("没有需要删除的列在数据中发现。")
        return df

    def convert_timestamp(self, df):
        """将Unix时间戳转换为年月日时分秒"""
        self.logger.info("开始转换acq_time列为datetime格式...")
        if "acq_time" in df.columns:
            # 记录转换前的缺失值
            initial_nulls = df["acq_time"].isnull().sum()
            # 处理可能的非数值型时间戳，coerce会将无法转换的值设为NaN
            df["acq_time"] = pd.to_numeric(df["acq_time"], errors="coerce")
            # 将有效时间戳转换为datetime格式
            df["acq_time"] = pd.to_datetime(df["acq_time"], unit="s", errors="coerce")
            # 记录转换后的缺失值
            final_nulls = df["acq_time"].isnull().sum()
            self.logger.info(f"已完成时间转换。转换前acq_time缺失值: {initial_nulls}，转换后缺失值: {final_nulls}。")
            if final_nulls > initial_nulls:
                self.logger.warning(f"在acq_time转换过程中，有 {final_nulls - initial_nulls} 个值因格式问题被转换为NaN。")
        elif "acqtime" in df.columns:
            # 处理 acqtime 列（如果存在的话）
            self.logger.info("发现acqtime列，尝试转换为datetime格式...")
            initial_nulls = df["acqtime"].isnull().sum()
            # 检查acqtime是否是Unix时间戳格式
            sample_value = df["acqtime"].dropna().iloc[0] if not df["acqtime"].dropna().empty else None
            self.logger.info(f"检测到的样本值: {sample_value}, 类型: {type(sample_value)}")
            if sample_value and (isinstance(sample_value, (int, float, np.integer, np.floating))) and sample_value > 1000000000:
                # 看起来是Unix时间戳，进行转换
                df["acq_time"] = pd.to_datetime(df["acqtime"], unit="s", errors="coerce")
                self.logger.info("已将acqtime作为Unix时间戳转换为datetime格式。")
            else:
                # 如果acqtime已经是字符串格式的时间，尝试直接转换
                df["acq_time"] = pd.to_datetime(df["acqtime"], errors="coerce")
                self.logger.info("已将acqtime作为字符串时间转换为datetime格式。")
            final_nulls = df["acq_time"].isnull().sum()
            self.logger.info(f"转换前acqtime缺失值: {initial_nulls}，转换后缺失值: {final_nulls}。")
            if final_nulls > initial_nulls:
                self.logger.warning(f"在acqtime转换过程中，有 {final_nulls - initial_nulls} 个值因格式问题被转换为NaN。")
        else:
            self.logger.warning("数据中没有acq_time或acqtime列，无法进行时间转换。")
        return df

    def convert_cog_true_head(self, df):
        """转换cog和true_head的值（除以100）"""
        self.logger.info("开始转换cog和true_head列...")
        for col in ["cog", "true_head"]:
            if col in df.columns:
                initial_nulls = df[col].isnull().sum()
                df[col] = pd.to_numeric(df[col], errors="coerce")
                df[col] = df[col] / 100
                final_nulls = df[col].isnull().sum()
                self.logger.info(f"已完成 {col} 列的换算（除以100）。换算前缺失值: {initial_nulls}，换算后缺失值: {final_nulls}。")
                if final_nulls > initial_nulls:
                    self.logger.warning(f"在 {col} 换算过程中，有 {final_nulls - initial_nulls} 个值因格式问题被转换为NaN。")
            else:
                self.logger.warning(f"数据中没有 {col} 列，无法进行换算。")
        return df

    def convert_lat_lon(self, df):
        """转换经纬度（除以1000000）"""
        self.logger.info("开始转换latitude和longitude列...")
        for col in ["latitude", "longitude"]:
            if col in df.columns:
                initial_nulls = df[col].isnull().sum()
                df[col] = pd.to_numeric(df[col], errors="coerce")
                # 检查数据是否需要转换（如果值很大，可能需要除以1000000）
                max_val = df[col].max()
                if pd.notna(max_val) and max_val > 1000:
                    df[col] = df[col] / 1000000
                    self.logger.info(f"已完成 {col} 列的换算（除以1000000）。")
                else:
                    self.logger.info(f"{col} 列的值看起来已经是正确的度数格式，无需转换。")
                final_nulls = df[col].isnull().sum()
                self.logger.info(f"换算前缺失值: {initial_nulls}，换算后缺失值: {final_nulls}。")
                if final_nulls > initial_nulls:
                    self.logger.warning(f"在 {col} 换算过程中，有 {final_nulls - initial_nulls} 个值因格式问题被转换为NaN。")
            else:
                self.logger.warning(f"数据中没有 {col} 列，无法进行换算。")
        return df

    def filter_mmsi_by_count(self, df, min_count=20):
        """删除出现次数小于min_count的mmsi"""
        self.logger.info(f"开始筛选mmsi轨迹，保留出现次数大于等于 {min_count} 的mmsi。")
        if "mmsi" in df.columns:
            initial_rows = len(df)
            # 过滤掉mmsi为空的行，以免影响计数
            df_temp = df.dropna(subset=['mmsi'])
            # 计算每个mmsi出现的次数
            mmsi_counts = df_temp["mmsi"].value_counts()
            # 筛选出出现次数足够的mmsi
            valid_mmsis = mmsi_counts[mmsi_counts >= min_count].index
            # 过滤数据
            df_filtered = df[df["mmsi"].isin(valid_mmsis)]
            deleted_rows = initial_rows - len(df_filtered)
            self.logger.info(f"已删除出现次数小于{min_count}的mmsi轨迹，共删除 {deleted_rows} 行。")
            self.logger.info(f"筛选后数据剩余 {len(df_filtered)} 行。")
            return df_filtered
        else:
            self.logger.warning("数据中没有mmsi列，无法进行轨迹筛选。")
            return df

    def sort_by_mmsi_and_time(self, df):
        """按mmsi分组并按时间排序"""
        self.logger.info("开始按mmsi和acq_time排序数据。")
        if "mmsi" in df.columns and "acq_time" in df.columns:
            # 确保acq_time是datetime类型才能正确排序
            if not pd.api.types.is_datetime64_any_dtype(df["acq_time"]):
                self.logger.warning("acq_time列不是datetime类型，尝试再次转换。")
                df["acq_time"] = pd.to_datetime(df["acq_time"], errors='coerce')

            df_sorted = df.sort_values(by=["mmsi", "acq_time"])
            self.logger.info("已按mmsi和时间排序完成。")
            return df_sorted
        else:
            self.logger.warning("数据中缺少mmsi或acq_time列，无法进行排序。")
            return df

    def generate_mmsi_mark(self, df):
        """
        生成mmsi_mark列。
        对每个mmsi的轨迹进行分段：
        1. 如果mmsi发生变化，则开始一个新的mmsi_mark。
        2. 如果同一mmsi的时间间隔超过24小时，也开始一个新的mmsi_mark。
        mmsi_mark从0开始编号。
        """
        self.logger.info("开始生成mmsi_mark列（从0开始编号）。")
        if "mmsi" in df.columns and "acq_time" in df.columns:
            if not pd.api.types.is_datetime64_any_dtype(df["acq_time"]):
                self.logger.error("acq_time列不是datetime类型，请确保在之前步骤中已正确转换。无法生成mmsi_mark。")
                return df

            # 确保数据已按mmsi和时间排序
            df = self.sort_by_mmsi_and_time(df)

            # --- 优化后的矢量化实现 ---
            # 计算mmsi变化
            mmsi_changed = (df['mmsi'] != df['mmsi'].shift(1)).fillna(True)

            # 计算时间间隔是否超过24小时（注意：shift(1)是与上一行比较）
            time_diff_hours = (df['acq_time'] - df['acq_time'].shift(1)).dt.total_seconds() / 3600
            long_gap = (time_diff_hours > 24).fillna(False) # 第一行时间差为NaN，不应触发新mark

            # 合并条件：mmsi变化 或 时间间隔过长
            # cumsum() 会将True视为1，False视为0，累加得到分段标记。
            # 因为我们希望从0开始，所以需要调整。
            df['mmsi_mark'] = (mmsi_changed | long_gap).cumsum() - 1

            # 确保第一行的mmsi_mark是0，因为cumsum() - 1 会让第一个非False的元素变为0
            # 实际上，如果第一个元素是True，cumsum()会从1开始，减1就是0。
            # 如果df为空，则不会执行。
            if not df.empty:
                df.loc[df.index[0], 'mmsi_mark'] = 0

            self.logger.info("已成功生成mmsi_mark列。")
            self.logger.info(f"生成了 {df['mmsi_mark'].nunique()} 个不同的轨迹段。")
            return df
        else:
            self.logger.warning("数据中缺少mmsi或acq_time列，无法生成mmsi_mark。")
            return df

    def _generate_report_content(self, input_filename, input_filepath, output_filepath, results_summary, detailed_logs):
        """
        根据模板生成Markdown格式的实验报告内容。
        """
        now = datetime.datetime.now()
        report_date = now.strftime("%Y-%m-%d")
        report_time = now.strftime("%H:%M:%S")

        python_v, pandas_v, sklearn_v, os_i = self._get_env_info()

        report_content = REPORT_TEMPLATE.format(
            report_date=report_date,
            report_time=report_time,
            input_file_name=input_filename,
            input_file_path=input_filepath,
            metadata_path=self.metadata_path,
            output_file_name=os.path.basename(output_filepath) if output_filepath else "N/A",
            output_file_path=output_filepath if output_filepath else "N/A",
            python_version=python_v,
            pandas_version=pandas_v,
            sklearn_version=sklearn_v,
            os_info=os_i,
            detailed_logs=detailed_logs,
            results_summary=results_summary
        )
        return report_content

    def process_file(self, filename):
        """处理单个文件的完整流程，并生成报告"""
        base_name = os.path.splitext(filename)[0]
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = f"{base_name}_report_{timestamp}.md"

        # 设置针对当前文件的logger
        self._setup_file_logger(log_filename)
        self.logger.info(f"============= 开始处理文件: {filename} =============")
        self.logger.info(f"本次实验报告将保存为: {log_filename}")

        # === 记录处理过程中的信息 ===
        initial_df_info = ""
        final_df_info = ""
        output_filepath = None
        current_input_filepath = os.path.join(self.input_dir, filename)

        # 1. 加载数据
        df = self.load_file(filename)
        if df is None:
            self.logger.error(f"文件 {filename} 处理失败，请检查日志。")
            self.logger.info(f"============= 文件处理结束: {filename} =============")
            # 生成一个简略的失败报告
            self._write_failure_report(log_filename, input_filename=filename, error_message=f"文件加载失败或格式不支持: {filename}")
            return False

        initial_rows, initial_cols = df.shape
        initial_df_info = f"初始数据共 {initial_rows} 行, {initial_cols} 列。"

        # 2. 删除不需要的列
        df = self.drop_unnecessary_columns(df)

        # 3. 时间转换
        df = self.convert_timestamp(df)

        # 4. 换算cog和true_head
        df = self.convert_cog_true_head(df)

        # 5. 换算经纬度
        df = self.convert_lat_lon(df)

        # 6. 删除出现次数少的mmsi轨迹
        df = self.filter_mmsi_by_count(df)

        # 7. 按mmsi和时间排序
        df = self.sort_by_mmsi_and_time(df)

        # 8. 生成mmsi_mark列
        df = self.generate_mmsi_mark(df)

        final_rows, final_cols = df.shape
        final_df_info = f"清洗后数据共 {final_rows} 行, {final_cols} 列。"
        
        # 显示清洗后数据的前5行
        if not df.empty:
            self.logger.info("清洗后数据示例（前5行）:")
            self.logger.info(f"\n{df.head(5).to_string()}")

        # 9. 保存处理后的数据
        output_filepath = self.save_data(df, filename)

        # === 收集所有日志信息 ===
        # 读取文件日志内容作为detailed_logs
        with open(os.path.join(self.report_dir, log_filename), 'r', encoding='utf-8') as f:
            detailed_logs_content = f.read()

        # === 结果与观察总结 ===
        results_summary = (
            f"- 原始数据: {initial_df_info}\n"
            f"- 清洗后数据: {final_df_info}\n"
            f"- 已删除不需要的列 ({', '.join(self.columns_to_drop)}中存在的)。\n"
            f"- `acq_time`、`cog`、`true_head`、`latitude`、`longitude` 列已进行数值转换和换算。\n"
            f"- 已删除出现次数低于 {20} (min_count) 的mmsi轨迹。\n"
            f"- 数据已按`mmsi`和`acq_time`排序。\n"
            f"- 已生成`mmsi_mark`列，用于标识独立的轨迹段，共 {df['mmsi_mark'].nunique() if 'mmsi_mark' in df.columns else 'N/A'} 个轨迹段。\n"
            f"- 请检查日志中的详细警告信息（如数值转换失败导致的NaN增多）。"
        )

        # 生成最终报告内容
        final_report_content = self._generate_report_content(
            input_filename=filename,
            input_filepath=current_input_filepath,
            output_filepath=output_filepath,
            results_summary=results_summary,
            detailed_logs=detailed_logs_content
        )

        # 将最终报告写入文件 (覆盖之前的日志文件，因为现在是完整的报告)
        with open(os.path.join(self.report_dir, log_filename), 'w', encoding='utf-8') as f:
            f.write(final_report_content)

        self.logger.info(f"完整实验报告已保存到: {os.path.join(self.report_dir, log_filename)}")
        self.logger.info(f"============= 文件处理完成: {filename} =============")
        return True

    def _write_failure_report(self, log_filename, input_filename, error_message):
        """
        生成一个简略的失败报告。
        """
        now = datetime.datetime.now()
        report_date = now.strftime("%Y-%m-%d")
        report_time = now.strftime("%H:%M:%S")
        python_v, pandas_v, sklearn_v, os_i = self._get_env_info()

        failure_report_content = f"""
# {report_date} {report_time} - 数据清洗实验报告 (失败)

## 目的
对船舶轨迹数据进行初步清洗，包括数据变换，处理缺失值和异常值，生成可用于后续模型训练的干净数据集。

## 使用数据
- 原始数据文件: `{input_filename}`
- 原始数据路径: `{os.path.join(self.input_dir, input_filename)}`
- 元数据参考: `{self.metadata_path}`

## 输出数据
- 清洗后数据文件: 处理失败，无输出
- 清洗后数据路径: N/A

## 环境
- Python 版本: {python_v}
- pandas 版本: {pandas_v}
- scikit-learn 版本: {sklearn_v}
- OS: {os_i}

## 实验步骤 (详细日志)
{error_message}

## 结果与观察
数据处理失败。详细错误信息请查看日志。

## 下一步计划
- 检查原始数据文件 `{input_filename}` 的完整性和格式。
- 根据错误信息调试代码。
"""
        with open(os.path.join(self.report_dir, log_filename), 'w', encoding='utf-8') as f:
            f.write(failure_report_content)

    def process_all_files(self):
        """处理输入目录中的所有CSV和Excel文件"""
        if not os.path.exists(self.input_dir):
            self.main_logger.error(f"输入目录 {self.input_dir} 不存在。请检查路径或创建该目录并将数据放入。")
            return

        supported_files = [
            f for f in os.listdir(self.input_dir)
            if f.lower().endswith(('.csv', '.xlsx', '.xls')) # 统一转小写进行匹配，更健壮
        ]

        if not supported_files:
            self.main_logger.warning(f"在 {self.input_dir} 目录中没有找到支持的文件（CSV或Excel）。")
            return

        self.main_logger.info(f"发现 {len(supported_files)} 个支持的文件，开始批量处理...")

        # 逐个处理文件
        for file in supported_files:
            self.process_file(file)

        self.main_logger.info("所有文件处理完成。")


if __name__ == "__main__":
    # 示例运行
    # 定义需要创建的目录路径
    directories = [
        '00_Data/Raw',
        '00_Data/Metadata',
        '01_Data/Cleaned',
        '06_Docs/Research_Logs'
    ]

    # 创建必要的目录
    for dir_path in directories:
        try:
            os.makedirs(dir_path, exist_ok=True)
            print(f"目录已创建或已存在：{dir_path}")
        except OSError as e:
            print(f"创建目录 {dir_path} 失败：{e}")

    # 初始化数据处理器并运行
    processor = AISDataProcessor()
    processor.process_all_files()