import glob
import os
import subprocess
import sys
from pathlib import Path

import torch
from Bio.PDB import PDBParser

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
PREPARATION_DIR = DATA_DIR / "Liposome_Algorithm_Experimentation_Preparation"
sys.path.insert(0, str(PROJECT_ROOT / "src" / "model"))

from feature_utils import get_clean_res_list, get_protein_feature

protein_dir = DATA_DIR / "plasma_protein"
p2rank_prediction_folder = PREPARATION_DIR / "p2rank_output_2744"
protein_output_dir = PREPARATION_DIR / "protein_dict_2744"
p2rank_dir = PROJECT_ROOT / "third_party" / "p2rank_2.3"

error_proteins = []  


os.makedirs(p2rank_prediction_folder, exist_ok=True)
os.makedirs(protein_output_dir, exist_ok=True)

# ==================================================


protein_files = glob.glob(os.path.join(protein_dir, "*.pdb"))
protein_names = [os.path.splitext(os.path.basename(f))[0] for f in protein_files]



print(f"找到 {len(protein_files)} 个蛋白质文件")

# ==================================================
protein_dict = {}
parser = PDBParser(QUIET=True)

for protein_file, pdb in zip(protein_files, protein_names):
    print(f"处理蛋白质: {pdb}")
    try:
        s = parser.get_structure(pdb, protein_file)
        # res_list = list(s.get_residues())
        res_list = get_clean_res_list(s.get_residues(), verbose=False, ensure_ca_exist=True)
        protein_dict[pdb] = get_protein_feature(res_list)
    except Exception as e:
        print(f"处理蛋白质 {pdb} 时出错: {str(e)}")
        error_proteins.append(pdb)  
        continue


if error_proteins:
    print("\n以下蛋白质处理过程中出错:")
    for protein in error_proteins:
        print(f"- {protein}")

    
    error_file = os.path.join(protein_output_dir, "error_proteins_2744.txt")
    with open(error_file, 'w') as f:
        f.write("\n".join(error_proteins))
    print(f"已将错误蛋白质列表保存至: {error_file}")
else:
    print("所有蛋白质均成功处理")


print("所有蛋白质处理完成")

# ==================================================
ds_file = os.path.join(p2rank_prediction_folder, "protein_list.ds")
print(ds_file)

with open(ds_file, "w") as f:
    for pdb in protein_names:
        f.write(str(protein_dir / f"{pdb}.pdb") + "\n")

print("开始运行p2rank口袋预测...")
launcher = [str(p2rank_dir / "prank.bat")] if os.name == "nt" else ["bash", str(p2rank_dir / "prank")]
subprocess.run(
    launcher + ["predict", ds_file, "-o", str(p2rank_prediction_folder / "p2rank"), "-threads", "1"],
    check=True,
)
print("p2rank预测完成")


torch.save(protein_dict, protein_output_dir / "protein_dict.pt")
torch.save(protein_names, protein_output_dir / "protein_names.pt")

