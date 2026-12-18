from tqdm import tqdm

from feature_utils import read_mol

import rdkit.Chem as Chem
import numpy as np
import math
import pandas as pd

from openbabel import pybel


def rotate_molecule(mol, angle_degrees):
    conf = mol.GetConformer()
    num_atoms = conf.GetNumAtoms()

    
    center = np.zeros(3)
    for i in range(num_atoms):
        center += np.array(conf.GetAtomPosition(i))
    center /= num_atoms

    
    angle_radians = math.radians(angle_degrees)
    cos_angle = math.cos(angle_radians)
    sin_angle = math.sin(angle_radians)
    rotation_matrix = np.array(
        [[cos_angle, sin_angle, 0],
         [-sin_angle, cos_angle, 0],
         [0, 0, 1]]
    )

    for i in range(num_atoms):
        atom_position = np.array(conf.GetAtomPosition(i)) - center  
        new_position = np.dot(rotation_matrix, atom_position) + center  
        conf.SetAtomPosition(i, new_position)


data = pd.read_csv(f'../CASFfinaldata.csv', engine='python', dtype=str)
for pdb in tqdm(data.pdb):
    sdf_fileName = f"../CASF-2016/coreset/{pdb}/{pdb}_ligand.sdf"
    mol2_fileName = f"../CASF-2016/coreset/{pdb}/{pdb}_ligand.mol2"
    mol, problem = read_mol(sdf_fileName, mol2_fileName)

    toFile = f'../CASF-R/{pdb}_ligand90.sdf'


    rotate_molecule(mol,90)

    w = Chem.SDWriter(toFile)
    w.write(mol)
    w.close()
    
    input_file = toFile
    output_file = f'../CASF-R/{pdb}/{pdb}_ligand.mol2'
    
        
    input_molecules = pybel.readfile('sdf', input_file)
    with open(output_file, 'w') as outfile:
        for molecule in input_molecules:
            outfile.write(molecule.write('mol2'))