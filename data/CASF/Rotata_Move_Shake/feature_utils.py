
import rdkit.rdBase as rdBase
import rdkit.Chem as Chem

from io import StringIO
import sys




def read_mol(sdf_fileName, mol2_fileName, verbose=False):
    # Chem.WrapLogs()
    '''
    指定log方式
    Tee the RDKit logs to Python’s stderr stream
    '''
    rdBase.WrapLogs()
    '''
    stderr
    获得这个类型的log
    '''
    stderr = sys.stderr
    '''
    sio后面没有用到，不用管
    '''
    sio = sys.stderr = StringIO()
    '''
    用rdkit读分子
    '''
    '''
    MolFromMolFile
    http://rdkit.chenzhaoqiang.com/basicManual.html?highlight=molfrommolfile
    先使用sdf（但是文档里面这个是用来读mol文件的）
    sanitize=False不进行消毒
    
    读出的格式为rdkit.Chem.rdchem.Mol
    '''
    mol = Chem.MolFromMolFile(sdf_fileName, sanitize=False)
    problem = False
    '''
    这里用trycatch来操作消毒
    '''
    try:
        '''
        SanitizeMol
        检查分子，如果出错就会报错
        被捕捉
        '''
        Chem.SanitizeMol(mol)
        '''
        RemoveHs
        删除氢原子
        '''
        mol = Chem.RemoveHs(mol)
        sm = Chem.MolToSmiles(mol)
    except Exception as e:
        sm = str(e)
        problem = True
    '''
    如果有错
    则试试mol2文件
    '''
    if problem:
        mol = Chem.MolFromMol2File(mol2_fileName, sanitize=False)
        problem = False
        try:
            '''
            同上
            如果报错，则problem变true
            '''
            Chem.SanitizeMol(mol)
            mol = Chem.RemoveHs(mol)
            sm = Chem.MolToSmiles(mol)
            problem = False
        except Exception as e:
            sm = str(e)
            problem = True

    '''
    不用管
    '''
    if verbose:
        print(sio.getvalue())
    sys.stderr = stderr
    '''
    上面一定可以读出mol
    但是mol不一定对
    如果sanitize没有通过，则problem为true
    在外面会加到problem的列表里面
    '''
    return mol, problem