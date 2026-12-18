from tqdm import tqdm

from feature_utils import read_mol

import rdkit.Chem as Chem
import numpy as np
import math
import pandas as pd

from openbabel import pybel




def move_molecule(mol):
    conf = mol.GetConformer()
    num_atoms = conf.GetNumAtoms()

  
    for i in range(num_atoms):
        atom_position = np.array(conf.GetAtomPosition(i))  
        new_position = atom_position + (5, 5, 5)  
        conf.SetAtomPosition(i, new_position)

def shake_molecule(mol):
    conf = mol.GetConformer()
    num_atoms = conf.GetNumAtoms()

    
    shake_nodes = 5.0
    for i in range(num_atoms):
        atom_position = np.array(conf.GetAtomPosition(i)) 
        new_position = atom_position + shake_nodes * (2 * np.random.rand(*atom_position.shape) - 1)  
        conf.SetAtomPosition(i, new_position)


data = pd.read_csv(f'../CASFfinaldata.csv', engine='python', dtype=str)
for pdb in tqdm(data.pdb):
    sdf_fileName = f"../CASF-2016/coreset/{pdb}/{pdb}_ligand.sdf"
    mol2_fileName = f"../CASF-2016/coreset/{pdb}/{pdb}_ligand.mol2"
    mol, problem = read_mol(sdf_fileName, mol2_fileName)

    toFile = f'../CASF-MS/{pdb}/{pdb}_ligand.sdf'

    

    move_molecule(mol)
    shake_molecule(mol)

    w = Chem.SDWriter(toFile)
    w.write(mol)
    w.close()

    
    input_file = toFile
    output_file = f'../CASF-MS/{pdb}/{pdb}_ligand.mol2'

    input_molecules = pybel.readfile('sdf', input_file)
    with open(output_file, 'w') as outfile:
        for molecule in input_molecules:
            outfile.write(molecule.write('mol2'))
