import csv
#用于解决原来的experiment.csv内容默认有字符串而无法被当成参数传入的问题。
# 原始CSV路径
input_csv = "experiments_1.csv"
# 转换类型后的新CSV路径
output_csv = "experiments_1_fixed.csv"

# 定义需要转换的字段类型
int_fields = ['exp_number', 'num_trials', 'num_epochs', 'batch_size', 'num_workers', 'data_dim', 'sequence_length']
float_fields = ['learning_rate', 'train_prop', 'test_prop', 'valid_prop', 'ndvi_filter', 'mpsi_filter']

# 读取原始CSV，转换类型后写入新CSV
with open(input_csv, 'r') as f_in, open(output_csv, 'w', newline='') as f_out:
    reader = csv.DictReader(f_in)
    writer = csv.DictWriter(f_out, fieldnames=reader.fieldnames)
    writer.writeheader()
    
    for row in reader:
        # 转换整数字段
        for field in int_fields:
            if row[field]:  # 非空才转换
                row[field] = int(row[field])
            else:
                row[field] = 0  # 空值默认0
        # 转换浮点字段
        for field in float_fields:
            if row[field]:  # 非空才转换
                row[field] = float(row[field])
            else:
                row[field] = 0.0  # 空值默认0.0
        # 写入新CSV（注意：写入时会自动转回字符串，但主脚本读取后可直接用eval转换）
        writer.writerow(row)

print(f"已生成类型转换后的CSV：{output_csv}")