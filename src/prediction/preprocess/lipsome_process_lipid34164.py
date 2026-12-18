import glob
import os
import sys
from pathlib import Path

import rdkit.Chem as Chem
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
PREPARATION_DIR = DATA_DIR / "Liposome_Algorithm_Experimentation_Preparation"
sys.path.insert(0, str(PROJECT_ROOT / "src" / "model"))

from feature_utils import extract_torchdrug_feature_from_mol

ligand_dir = DATA_DIR / "Lipid_Library" / "Lipid"
ligand_processed_dir = PREPARATION_DIR / "processed_34164"
ligand_dict_dir = PREPARATION_DIR / "compound_dict_34164"

os.makedirs(ligand_processed_dir, exist_ok=True)
os.makedirs(ligand_dict_dir, exist_ok=True)

# ==================================================



ligand_files = glob.glob(os.path.join(ligand_dir, "*.sdf"))
ligand_names = [os.path.splitext(os.path.basename(f))[0] for f in ligand_files]


print(f"找到 {len(ligand_files)} 个配体文件")

# ==================================================
compound_dict = {}
processed_ligands = {}

for ligand_file, ligand_name in zip(ligand_files, ligand_names):
    print(f"处理配体: {ligand_name}")

    
    rdkitMolFile = os.path.join(ligand_processed_dir, f"{ligand_name}_from_rdkit.sdf")
    processed_ligands[ligand_name] = rdkitMolFile

    try:
        
        mol = Chem.MolFromMolFile(ligand_file, sanitize=False)
        if mol is None:
            raise ValueError("无法读取分子文件")

        
        Chem.SanitizeMol(mol)
        mol = Chem.RemoveHs(mol)
        smiles = Chem.MolToSmiles(mol)

        
        m_order = list(mol.GetPropsAsDict(includePrivate=True, includeComputed=True).get('_smilesAtomOutputOrder', []))
        if not m_order:
            m_order = list(range(mol.GetNumAtoms()))

        mol = Chem.RenumberAtoms(mol, m_order)

        
        w = Chem.SDWriter(rdkitMolFile)
        w.write(mol)
        w.close()

        
        molin = Chem.MolFromMolFile(rdkitMolFile)
        compound_dict[ligand_name] = extract_torchdrug_feature_from_mol(molin, has_LAS_mask=True)
    except Exception as e:
        print(f"处理配体 {ligand_name} 时出错: {str(e)}")
        continue



print("所有配体处理完成")


torch.save(compound_dict, ligand_dict_dir / "compound_dict.pt")
torch.save(ligand_names, ligand_dict_dir / "ligand_names.pt")