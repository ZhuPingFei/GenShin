import os
import re
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
PREPARATION_DIR = DATA_DIR / "Liposome_Algorithm_Experimentation_Preparation"
p2rank_prediction_folder = PREPARATION_DIR / "p2rank_output_2744"
protein_dict_dir = PREPARATION_DIR / "protein_dict_2744"
compound_dict_dir = PREPARATION_DIR / "compound_dict_34164"

protein_dict = torch.load(protein_dict_dir / "protein_dict.pt")
protein_names = torch.load(protein_dict_dir / "protein_names.pt")
print("读取完成")
print("读取配体")
compound_dict = torch.load(compound_dict_dir / "compound_dict.pt")
ligand_names = torch.load(compound_dict_dir / "ligand_names.pt")
print("读取完成,开始暂存")

info_dir = PREPARATION_DIR / "info"
os.makedirs(info_dir, exist_ok=True)

info = []
for pdb in protein_names:
    print(pdb)
    for ligand_name in ligand_names:
        
        if pdb not in protein_dict :
            break

        if ligand_name not in compound_dict:
            break

        
        p2rank_file = p2rank_prediction_folder / "p2rank" / f"{pdb}.pdb_predictions.csv"
        if os.path.exists(p2rank_file):
            try:
                pocket_df = pd.read_csv(p2rank_file)
                pocket_df.columns = pocket_df.columns.str.strip()
                pocket_coms = pocket_df[['center_x', 'center_y', 'center_z']].values

                for i, com in enumerate(pocket_coms):
                    pocket_center = ",".join([str(round(a, 3)) for a in com])
                    info.append([pdb, ligand_name, f"pocket_{i + 1}", pocket_center])
            except Exception as e:
                print(f"处理 {pdb} 口袋时出错: {str(e)}")


info_df = pd.DataFrame(info, columns=['protein_name', 'compound_name', 'pocket_name', 'pocket_com'])
print(f"共生成 {len(info_df)} 个蛋白质-配体-口袋组合")
info_df.to_csv(info_dir / "info_34164_2744.csv")

print("暂存完成")
torch.save(info_df, info_dir / "info_allprotein.pt")


# ==================================================
def split_info_by_head_number(info_df,
                              output_dir=info_dir / "split_by_head_allprotein"):
    
    
    os.makedirs(output_dir, exist_ok=True)

    print("开始按head编号拆分info数据...")

    for i in range(1, 74):
        
        head_num = f"head{i:02d}"

        
        pattern = r'.*' + re.escape(head_num) + r'.*'
        mask = info_df['compound_name'].str.contains(pattern, na=False)
        head_df = info_df[mask].copy()

        if not head_df.empty:
            
            csv_filename = os.path.join(output_dir, f"info_{head_num}.csv")
            head_df.to_csv(csv_filename, index=False)

            
            pt_filename = os.path.join(output_dir, f"info_{head_num}.pt")
            torch.save(head_df, pt_filename)

            print(f"已保存 {head_num}: {len(head_df)} 行数据")
        else:
            print(f"警告: 未找到包含 {head_num} 的数据")

    print(f"\n所有文件已保存到 {output_dir} 目录")
    return output_dir



split_info_dir = split_info_by_head_number(info_df)
print(f"拆分完成，文件保存在: {split_info_dir}")
