# PDBbind v2020

Supply the general set and merge the refined set into it. Place each complex directly under
`general set/<pdb>/` using lowercase PDB IDs. Keep the space in the directory name.

```text
data/PDBbind/
  general set/
    1a1e/
      1a1e_protein.pdb
      1a1e_ligand.sdf
      1a1e_ligand.mol2
  index/
    INDEX_general_PL_data.2020
    INDEX_general_PL_name.2020
  splits/
    timesplit_no_lig_overlap_val
    timesplit_test
```

The ligand reader tries SDF first and falls back to MOL2. 

Raw structures and index files are
user-supplied. 

The two bundled ID lists come from [EquiBind](https://github.com/HannesStark/EquiBind/tree/main/data).

They designate 968 validation and 363 test complexes. 

Other IDs are assigned to training.

Every pocket of a complex inherits its split.

Check the log for other rejected complexes.

Intermediate chain files and P2Rank predictions are written to `intermediate/`.

The resulting `dataset/processed/` directory contains `data.pt` (the pocket table with its
`group` column), `protein.pt` and `compound.pt`. 

Regenerate all three together when inputs change.
