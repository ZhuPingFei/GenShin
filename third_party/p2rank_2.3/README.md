
P2Rank 
======
Ligand-binding site prediction based on machine learning.

基于机器学习的配体结合位点预测。

<p align="center">
    <img src="http://siret.ms.mff.cuni.cz/krivak/p2rank/figures/points2_small.png" width="600">
</p>

[![version 2.3](https://img.shields.io/badge/version-2.3-green.svg)](/build.gradle)
[![Build Status](https://travis-ci.org/rdk/p2rank.svg?branch=master)](https://travis-ci.org/rdk/p2rank)
[![License: MIT](http://img.shields.io/badge/license-MIT-blue.svg?style=flat)](/LICENSE.txt)

### Description描述

P2Rank is a stand-alone command line program that predicts ligand-binding pockets from a protein structure. It achieves high prediction success rates without relying on an external software for computation of complex features or on a database of known protein-ligand templates. 

P2Rank是一个独立的命令行程序，可以==从蛋白质结构中预测配体结合口袋==。它实现了高的预测成功率，而==不依赖于用于计算复杂特征的外部软件或已知蛋白质配体模板的数据库==。

### Requirements所需环境

* Java 8 to 15
* PyMOL 1.7 (or newer) for viewing visualizations (optional)

P2Rank is tested on Linux, macOS, and Windows. 
On Windows, it is recommended to use the `bash` console to execute the program instead of `cmd` or `PowerShell`.

P2Rank在Linux、macOS和Windows上进行了测试。在Windows上，建议使用“bash”控制台执行程序，而不是“cmd”或“PowerShell”。

### Setup准备

P2Rank requires no installation. Binary packages are available as GitHub Releases.

P2Rank无需安装。二进制软件包以GitHub版本的形式提供。

* **Download**: https://github.com/rdk/p2rank/releases
* Source code: https://github.com/rdk/p2rank
* Datasets: https://github.com/rdk/p2rank-datasets

### Usage使用方法

<pre>
<b>prank</b> predict -f test_data/1fbl.pdb         # predict pockets on a single pdb file 
</pre>  
按上面命令行使用





See more usage examples below...

### Algorithm

P2Rank makes predictions by scoring and clustering points on the protein's solvent accessible surface. 
Ligandability score of individual points is determined by a machine learning based model trained on the dataset of known protein-ligand complexes. 
For more details see the slides and publications.

P2Rank通过在==蛋白质的溶剂可及表面==上==对点进行评分和聚类==来进行预测。通过在已知蛋白质-配体复合物的数据集上训练的基于机器学习的模型来确定单个点的可配合力得分。有关更多详细信息，请参阅幻灯片和出版物。

Presentation slides introducing the original version of the algorithm: [Slides (pdf)](http://bit.ly/p2rank_slides)  

演示幻灯片介绍算法的原始版本

### Publications

If you use P2Rank, please cite relevant papers:

* [Software article](https://doi.org/10.1186/s13321-018-0285-8) in JChem about P2Rank pocket prediction tool  
 Krivak R, Hoksza D. *P2Rank: machine learning based tool for rapid and accurate prediction of ligand binding sites from protein structure.* Journal of Cheminformatics. 2018 Aug.
* [Web-server article](https://doi.org/10.1093/nar/gkz424) in NAR about the web interface accessible at [prankweb.cz](https://prankweb.cz)  
 Jendele L, Krivak R, Skoda P, Novotny M, Hoksza D. *PrankWeb: a web server for ligand binding site prediction and visualization.* Nucleic Acids Research, Volume 47, Issue W1, 02 July 2019, Pages W345-W349 
* [Conference paper](https://doi.org/10.1007/978-3-319-21233-3_4) introducing P2Rank prediction algorithm  
 Krivak R, Hoksza D. *P2RANK: Knowledge-Based Ligand Binding Site Prediction Using Aggregated Local Features.* International Conference on Algorithms for Computational Biology 2015 Aug 4 (pp. 41-52). Springer
* [Research article](https://doi.org/10.1186/s13321-015-0059-5) in JChem about PRANK rescoring algorithm  
 Krivak R, Hoksza D. *Improving protein-ligand binding site prediction accuracy by classification of inner pocket points using local features.* Journal of Cheminformatics. 2015 Dec.

### Build from sources

This project uses [Gradle](https://gradle.org/) build system via included Gradle wrapper. 
On Windows use `bash` to execute build commands (`bash` is installed as a part of [Git for Windows](https://git-scm.com/download/win)). 

```bash
git clone https://github.com/rdk/p2rank.git && cd p2rank
./make.sh       

./unit-tests.sh    # optionally you can run tests to check everything works fine on your machine        
./tests.sh quick   # runs further tests
```
Now you can run the program via:
```bash
distro/prank       # standard mode that logs to distro/log/prank.log
./prank.sh         # development mode that logs to console
```

Usage Examples
--------------

Following commands can be executed in the installation directory.

### Print help

~~~bash
prank help
~~~

### Predict ligand binding sites (P2Rank algorithm)

### ==另一种方法（tankbind用的方法）==

ds文件是pdb的文件和路径

-o是输出的位置

~~~bash
prank predict test.ds                             # run on the whole dataset (containing list of pdb files)

prank predict -f test_data/1fbl.pdb               # run on single pdb file
prank predict -f test_data/1fbl.pdb.gz            # run on single gzipped pdb file

prank predict -threads 8              test.ds     # specify no. of working threads for parallel processing
prank predict -o output_here          test.ds     # explicitly specify output directory
prank predict -c conservation.groovy  test.ds     # specify configuration file (conservation.groovy  
                                                  # uses different prediction model and parameters)
~~~

### Evaluate prediction model
...on a file or a dataset with known ligands.

~~~bash
prank eval-predict -f test_data/1fbl.pdb
prank eval-predict test.ds
~~~

### Prediction output ==输出的文件==

   For each file in the dataset P2Rank produces several output files:

对于数据集中的每个文件，P2Rank会生成几个输出文件：

   * `<pdb_file_name>_predictions.csv`: contains an ordered list of predicted pockets, their scores, coordinates 
      of their centers together with a list of adjacent residues, and a list of adjacent protein surface atoms
   * 包含==预测口袋的有序列表、它们的分数、它们的中心坐标以及相邻残基的列表和相邻蛋白质表面原子的列表==
   * `<pdb_file_name>_residues.csv`: contains list of all residues from the input protein with their scores, 
      mapping to predicted pockets and calibrated probability of being a ligand-binding residue
   * 包含==输入蛋白质的所有残基及其分数的列表==，映射到==预测的口袋和作为配体结合残基的校准概率==
   * PyMol visualization (`.pml` script with data files) 
   * PyMol可视化（带有数据文件的`.pml`脚本）

   If coordinates of SAS points that belong to predicted pockets are needed, they can be found
   in `visualizations/data/<pdb_file_name>_points.pdb`. There "Residue sequence number" (23-26) of HETATM record 
   corresponds to the rank of the corresponding pocket (points with value 0 do not belong to any pocket).

如果需要属于预测口袋的==SAS点的坐标==，可以在`visualizations/data/<pdb_file_name>_points.pdb`中找到。HETATM记录的“残差序列号”（23-26）对应于相应口袋的等级（值为0的点不属于任何口袋）。

### Configuration

You can override the default params with a custom config file:

~~~bash
prank predict -c config/example.groovy  test.ds
prank predict -c example.groovy         test.ds
~~~


It is also possible to override the default params on the command line using their full name.

~~~bash
prank predict                   -seed 151 -threads 8  test.ds   #  set random seed and number of threads, override defaults
prank predict -c example.groovy -seed 151 -threads 8  test.ds   #  override defaults as well as values from example.groovy
~~~

P2Rank has numerous configurable parameters. 
To see the list of standard params look into `config/default.groovy` and other example config files in this directory.
To see the complete commented list of all (including undocumented) 
params see [Params.groovy](https://github.com/rdk/p2rank/blob/develop/src/main/groovy/cz/siret/prank/program/params/Params.groovy) in the source code.

### Rescoring (PRANK algorithm)

In addition to predicting new ligand binding sites, 
P2Rank is also able to rescore pockets predicted by other methods 
(Fpocket, ConCavity, SiteHound, MetaPocket2, LISE and DeepSite are supported at the moment).

~~~bash
prank rescore test_data/fpocket.ds
prank rescore fpocket.ds                 # test_data/ is default 'dataset_base_dir'
prank rescore fpocket.ds -o output_dir   # test_output/ is default 'output_base_dir'       
prank eval-rescore fpocket.ds            # evaluate rescoring model
~~~

## Comparison with Fpocket

[Fpocket](https://github.com/Discngine/fpocket) is a widely used open source ligand binding site prediction program.
It is fast, easy to use and well documented. As such, it was a great inspiration for this project.
Fpocket is written in C, and it is based on a different geometric algorithm.

Some practical differences:

* **Fpocket**
    - has a much smaller memory footprint 
    - runs faster when executed on a single protein
    - produces a high number of less relevant pockets (and since the default scoring function isn't very effective the most relevant pockets often doesn't get to the top)
    - contains MDpocket algorithm for pocket predictions from molecular trajectories 
    - still better documented
* **P2Rank** 
    - achieves significantly higher identification success rates when considering top-ranked pockets
    - produces a smaller number of more relevant pockets
    - speed:
        + slower when running on a single protein (due to JVM startup cost)
        + approximately as fast on average running on a big dataset on a single core
        + due to parallel implementation potentially much faster on multi-core machines
    - higher memory footprint (~1G but doesn't grow much with more parallel threads)

Both Fpocket and P2Rank have many configurable parameters that influence behaviour of the algorithm and can be tweaked to achieve better results for particular requirements.


## Thanks

This program builds upon software written by other people, either through library dependencies or through code included in its source tree (where no library builds were available). Notably:
* FastRandomForest by Fran Supek (https://code.google.com/archive/p/fast-random-forest/)
* KDTree by Rednaxela (http://robowiki.net/wiki/User:Rednaxela/kD-Tree)
* BioJava (https://github.com/biojava)
* Chemistry Development Kit (https://github.com/cdk)
* Weka (http://www.cs.waikato.ac.nz/ml/weka/)

## Contributing

We welcome any bug reports, enhancement requests, and other contributions. To submit a bug report or enhancement request, please use the [GitHub issues tracker](https://github.com/rdk/p2rank/issues). For more substantial contributions, please fork this repo, push your changes to your fork, and submit a pull request with a good commit message. 
