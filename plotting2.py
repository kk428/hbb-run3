import json
import fsspec
import re
import hist
import dask
import awkward as ak
import hist.dask as hda
import dask_awkward as dak
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math

from coffea import util, processor
# from coffea.nanoevents import NanoEventsFactory, NanoAODSchema
from coffea.analysis_tools import Weights
from coffea.dataset_tools import (
    apply_to_fileset,
    max_chunks,
    preprocess,
)

import dask
from dask.diagnostics import ProgressBar
from fastparquet import ParquetFile

from xsecs import xsecs

import warnings
warnings.filterwarnings('ignore')

# BR_WQQ = 0.676
# BR_ZQQ = 0.69911

# xsecs = {}

# # VBS Signal
# xsecs["VBS_SSWmWmToJets_5f_LO_5M"] = 0.1208
# xsecs["VBS_SSWpWpToJets_5f_LO_5M"] = 0.2944
# xsecs["VBS_OSWmWpTo4Q_5f_LO_5M"] = 1.109
# # xsecs["VBSZWmToJets_5f_LO_5M"] = 0.2857 # Jets to MET! also pick a better name
# # xsecs["VBSZWpToJets_5f_LO_5M"] = 0.4415 # Jets to MET!
# xsecs["VBSZWmTo4Jets_5f_LO"] = 0.2854
# xsecs["VBSZWpTo4Q_5f_LO"] = 0.4418
# xsecs["VBSZZToJets_5f_LO"] = 0.1771

# # QCD-HT (obtained by Cristina manually with genXsecAnalyzer)
# xsecs["QCD_HT-40to70"] = 311600000.0
# xsecs["QCD_HT-70to100"] = 58520000.0
# xsecs["QCD_HT-100to200"] = 25220000.0

# xsecs["QCD_HT-200to400"] = 1963000.0
# xsecs["QCD_HT-400to600"] = 94870.0
# xsecs["QCD_HT-600to800"] = 13420.0
# xsecs["QCD_HT-800to1000"] = 2992.0
# xsecs["QCD_HT-1000to1200"] = 879.1
# xsecs["QCD_HT-1200to1500"] = 384.5
# xsecs["QCD_HT-1500to2000"] = 125.5
# xsecs["QCD_HT-2000"] = 25.78

# # Diboson
# xsecs["WW"] = 116.8 # 173.4 (116.8 at NNLO) 
# xsecs["WZ"] = 54.3
# xsecs["ZZ"] = 16.7

# # Diboson extra
# xsecs["ZZto2L2Q"] = 2.36
# xsecs["ZZto2Nu2Q"] = 4.48
# xsecs["ZZto4L"] = 0.170
# xsecs["ZZto2L2Nu"] = 0.674
# xsecs["WZtoLNu2Q"] = 12.368
# xsecs["WZto2L2Q"] = 3.696
# xsecs["WZto3LNu"] = 1.786
# xsecs["WZto2Nu2Q"] = 6.393
# xsecs["WZtoL3Nu"] = 3.077
# xsecs["WWto4Q"] = 78.79
# xsecs["WWtoLNu2Q"] = 76.16
# xsecs["WWto2L2Nu"] = 18.41

# xsecs["ZZto4Q_1Jets-4FS"] = 7.832
# xsecs["WWto4Q_1Jets-4FS"] = 50.79
# xsecs["WZto4Q-1Jets-4FS"] = 24.88


# params_list = ['FatJet0_pt','FatJet0_phi','FatJet0_eta','FatJet0_msd','FatJet0_n2b1',
#                'FatJet0_n3b1','FatJet0_tau1','FatJet0_tau2','FatJet0_tau3','FatJet0_pnetMass',
#                'FatJet0_pnetWithMassQCD','FatJet0_pnetWithMassTvsQCD','FatJet0_pnetWithMassWvsQCD',
#                'FatJet0_pnetWithMassZvsQCD','FatJet0_pnetQCD','FatJet0_pnetQCD0HF',
#                'FatJet0_pnetQCD1HF','FatJet0_pnetQCD2HF','FatJet0_pnetTXbb','FatJet0_pnetTXcc',
#                'FatJet0_pnetTXqq','FatJet0_pnetTXgg','FatJet0_pnetTXte','FatJet0_pnetTXtm',
#                'FatJet0_pnetTXtt','FatJet1_pt','FatJet1_phi','FatJet1_eta','FatJet1_msd',
#                'FatJet1_n2b1','FatJet1_n3b1','FatJet1_tau1','FatJet1_tau2','FatJet1_tau3',
#                'FatJet1_pnetMass','FatJet1_pnetWithMassQCD','FatJet1_pnetWithMassTvsQCD',
#                'FatJet1_pnetWithMassWvsQCD','FatJet1_pnetWithMassZvsQCD','FatJet1_pnetQCD',
#                'FatJet1_pnetQCD0HF','FatJet1_pnetQCD1HF','FatJet1_pnetQCD2HF','FatJet1_pnetTXbb',
#                'FatJet1_pnetTXcc','FatJet1_pnetTXqq','FatJet1_pnetTXgg','FatJet1_pnetTXte',
#                'FatJet1_pnetTXtm','FatJet1_pnetTXtt','weight','Jet0_pt','Jet0_eta','Jet0_phi',
#                'Jet0_mass','Jet1_pt','Jet1_eta','Jet1_phi','Jet1_mass','Jet2_pt','Jet2_eta',
#                'Jet2_phi','Jet2_mass','JetClosestFatJet0_pt','JetClosestFatJet0_eta',
#                'JetClosestFatJet0_phi','JetClosestFatJet0_mass']

params_list = ['GenBoson_pt', 'GenFlavor', 'nFatJet', 'nJet', 'FatJet0_pt',
               'FatJet0_phi', 'FatJet0_eta', 'FatJet0_msd', 'FatJet0_msdmatched',
               'FatJet0_n2b1', 'FatJet0_n3b1', 'FatJet1_pt', 'FatJet1_phi', #FatJet1 substruct
               'FatJet1_eta', 'FatJet1_msd', 'VBFPair_mjj', 'VBFPair_deta',
               'Photon0_pt', 'Photon0_phi', 'Photon0_eta', 'MET', 'weight',
               'genWeight', 'FatJet0_ParTPQCD', 'FatJet0_ParTPXbb', 'FatJet0_ParTPXcc',
               'FatJet0_ParTPXqq', 'FatJet0_ParTPXcs', 'FatJet0_ParTPXbbVsQCD',
               'FatJet0_ParTPXccVsQCD', 'FatJet0_ParTPXbbXcc',
               'FatJet0_ParTmassGeneric', 'FatJet0_ParTmassX2p', 'FatJet1_ParTPQCD',
               'FatJet1_ParTPXbb', 'FatJet1_ParTPXcc', 'FatJet1_ParTPXqq',
               'FatJet1_ParTPXcs', 'FatJet1_ParTPXbbVsQCD', 'FatJet1_ParTPXccVsQCD',
               'FatJet1_ParTPXbbXcc', 'FatJet1_ParTmassGeneric', 'FatJet1_ParTmassX2p',
               'Jet0_pt', 'Jet0_eta', 'Jet0_phi', 'Jet0_mass', 'Jet1_pt', 'Jet1_eta',
               'Jet1_phi', 'Jet1_mass', 'Jet2_pt', 'Jet2_eta', 'Jet2_phi', 'Jet2_mass',
               'JetClosestFatJet0_pt', 'JetClosestFatJet0_eta',
               'JetClosestFatJet0_phi', 'JetClosestFatJet0_mass']

def isData(name):
    """True for data samples (JetMET*, Muon*), False for MC."""
    return re.match("JetMET.*", name) is not None or re.match("Muon.*", name) is not None

def readInPrelim(sumw_json):
    """Read sample names, number of files and sumw from the JSON written by print_sumw.py.

    The JSON looks like {sample: {"sumw": total, "n_files": number of files}}.
    Returns lists of names and file counts, and a dict {sample: sumw}.
    """
    with open(sumw_json) as f:
        info = json.load(f)
    data_names = list(info.keys())
    data_lengths = [info[name]["n_files"] for name in data_names]
    sumws = {name: info[name]["sumw"] for name in data_names}
    return data_names, data_lengths, sumws

# Read in files prepared on EOS that I copied
def readInFiles(data_names, data_lengths, path): #, names_to_combine):
    filesets = {f"{name}": [f"{path}/{name}/parquet/nominal/ttbar/part"
                        + str(i)+ ".parquet" for i in range(data_lengths[j])]
            for j, name in enumerate(data_names)}
    return filesets

def combineSets(names_to_combine, dict_of_frames):
    for com in names_to_combine:
        r = re.compile(com)
        matched = list(filter(r.match, list(dict_of_frames.keys())))
        temp = []
        for sample in matched:
            temp.append(dict_of_frames[sample])
        dict_of_frames[com.replace(".*", "")] = pd.concat(temp)
    
        for sample in matched:
            dict_of_frames.pop(sample, None)
    return dict_of_frames

def getDictofFrames(filesets, names_to_combine=[], params=['FatJet0_msd', 'Jet0_mass', 'Jet1_mass'], xsec=False,
                    sumws=None):
    dict_of_frames = {}
    for key in list(filesets.keys()):
        print(key)
        frames = []
        for i in range(len(filesets[key])):
            try:
                pf_temp = ParquetFile(filesets[key][i])
            except FileNotFoundError:
                # print("Failed to find file: " + str(i))
                continue
            if(xsec):
                df_temp = pf_temp.to_pandas()*xsecs[key]
            else:
                df_temp = pf_temp.to_pandas()

            frames.append(df_temp[params])

        if(len(frames)==0):
            print(f"  No parquet files found for {key}, skipping it.")
            continue
        df = pd.concat(frames)
        dict_of_frames[key] = df

        # Normalise each sample by its sum of generator weights (sumw from print_sumw.py).
        # This is done before any samples are combined, so every slice (e.g. each QCD HT bin)
        # is divided by its own sumw.
        if(sumws is not None and "weight" in params):
            if(isData(key)):
                df['slice_w'] = df['weight']
            elif(sumws.get(key, 0) > 0):
                df['slice_w'] = df['weight']/sumws[key]
            else:
                print(f"  WARNING: no sumw for {key}; its slice_w is set to NaN.")
                df['slice_w'] = np.nan
        if("weight" in params):
            # If data is involved, just use 1 for the xsec
            jet_pattern = re.compile("JetMET.*")
            mu_pattern = re.compile("Muon.*")
            if(jet_pattern.match(key) or mu_pattern.match(key)):
                dict_of_frames[key]['xsec'] = np.ones(len(dict_of_frames[key]['weight']))
            # Else, assign correct xsec
            else:
                dict_of_frames[key]['xsec'] = np.ones(len(dict_of_frames[key]['weight']))*xsecs[key]
            
    if(len(names_to_combine)!=0):
        dict_of_frames = combineSets(names_to_combine, dict_of_frames)
    return dict_of_frames

def compressDict(dict_of_frames):
    # dict_of_frames['Tops'] = pd.concat([dict_of_frames['Tbar'],dict_of_frames['TT'], dict_of_frames['TWminus']])
    # dict_of_frames.pop('Tbar', None)
    # dict_of_frames.pop('TT', None)
    # dict_of_frames.pop('TWminus', None)
    
    # dict_of_frames['ggF'] = pd.concat([dict_of_frames['ggZH'],dict_of_frames['GluGluH']])
    # dict_of_frames.pop('ggZH', None)
    # dict_of_frames.pop('GluGluH', None)
    
    # dict_of_frames['VBFV'] = pd.concat([dict_of_frames['VBFW'], dict_of_frames['VBFZ']])
    # dict_of_frames.pop('VBFW', None)
    # dict_of_frames.pop('VBFZ', None)
    
    # dict_of_frames['VH'] = pd.concat([dict_of_frames['ZH'], dict_of_frames['WH']])
    # dict_of_frames.pop('ZH', None)
    # dict_of_frames.pop('WH', None)

    try:
        dict_of_frames['VV_amcatnlo'] = pd.concat([ dict_of_frames['WWto4Q_1Jets-4FS'], dict_of_frames['WZto4Q-1Jets-4FS'],
                                           dict_of_frames['ZZto4Q_1Jets-4FS']])
        
        dict_of_frames.pop('WWto4Q_1Jets-4FS', None)
        dict_of_frames.pop('WZto4Q-1Jets-4FS', None)
        dict_of_frames.pop('ZZto4Q_1Jets-4FS', None)

    except:
        print("No VV amcatnlo found.")
    try:
        dict_of_frames['VV_LO'] = pd.concat([ dict_of_frames['WW'], dict_of_frames['WZ'],
                                           dict_of_frames['ZZ']])
        
        dict_of_frames.pop('WW', None)
        dict_of_frames.pop('WZ', None)
        dict_of_frames.pop('ZZ', None)
    except:
        print("No VV LO found.")
    
    
    
    return dict_of_frames

def processFiles(sumw_json, names_to_combine=[],
                 params=['FatJet0_msd', 'Jet0_mass', 'Jet1_mass'],
                 compress=True, xsec=False, path="/uscms/home/kkrzyzan/nobackup/ww"):
    """Load the parquet files of every sample listed in sumw_json (written by print_sumw.py).

    If "weight" is in params, each sample gets a 'slice_w' column: weight / sumw for MC,
    weight for data.
    """
    data_names, data_lengths, sumws = readInPrelim(sumw_json)
    filesets = readInFiles(data_names, data_lengths, path)
    dict_of_frames = getDictofFrames(filesets, names_to_combine, params, xsec, sumws)
    if(compress):
        dict_of_frames = compressDict(dict_of_frames)
    return dict_of_frames


# Making plots
    
def plotSourcesStacked(dict_of_what, names, parameter, bins = np.arange(0,500,10), 
                title="", cm=0, color=None, log=True):
    n, bins0, patches = plt.hist([[x for xs in list(dict_of_what[name][parameter]) for x in xs] 
                                  for name in names],
                                 bins = bins, log = log, label = names, stacked=True,
                                 color=color)
    if(cm!=0):
        for c, p in zip(np.arange(0, len(names))/(len(names)-1), patches):
            plt.setp(p, 'facecolor', cm(c))

    plt.legend(bbox_to_anchor=(1, 1))
    plt.ylabel("Frequency")
    plt.xlabel(parameter)
    plt.title(title)

def plotSources(dict_of_what, names, parameter, bins = np.arange(0,500,10), title="", stacked=True, cm=0, color=None, log=True, show=False):
    if(not stacked):
        for name in names:
            plt.hist(dict_of_what[name][parameter], bins = bins,
                     log = log, histtype='step', label = name)
    else:
        n, bins0, patches = plt.hist([dict_of_what[name][parameter] for name in names],
                                     bins = bins, log = log, label = names, stacked=True,
                                     color=color)
        if(cm!=0):
            for c, p in zip(np.arange(0, len(names))/(len(names)-1), patches):
                plt.setp(p, 'facecolor', cm(c))

    plt.legend(bbox_to_anchor=(1, 1))
    plt.ylabel("Frequency")
    plt.xlabel(parameter)
    plt.title(title)
    if(show):
        plt.show()
    if(not show): 
        plt.savefig("1D/stacked/" + parameter + ".png", bbox_inches='tight')
        plt.clf()

def plotSourcesNotStacked(dict_of_what, names, parameter, bins = np.arange(0,500,10), title="", log=True):
    n = len(names)
    colors = plt.cm.Spectral(np.linspace(0,1,n))
    for i, name in enumerate(names):
        plt.hist(dict_of_what[name][parameter], bins = bins, density=True,
                 log = log, histtype='step', label = name, color=colors[i])

    plt.legend(bbox_to_anchor=(1, 1))
    plt.ylabel("Frequency")
    plt.xlabel(parameter)
    plt.title(title)
    plt.savefig("1D/shape/" + parameter + ".png", bbox_inches='tight')
    plt.clf()

def plotCut(dict_of_what, names, parameter, bins = np.arange(0,500,10), lower_lim = 0, 
            upper_lim= np.inf, title="", cm=0, color=None, log=True, show=True):

    n, bins0, patches = plt.hist([dict_of_what[name][parameter]
                                    [np.logical_and(dict_of_what[name][parameter]>lower_lim, 
                                  dict_of_what[name][parameter]<upper_lim)] for name in names],
                                 bins = bins, log = log, label = names, stacked=True,
                                 color=color)
    if(cm!=0):
        for c, p in zip(np.arange(0, len(names))/(len(names)-1), patches):
            plt.setp(p, 'facecolor', cm(c))

    plt.legend(bbox_to_anchor=(1, 1))
    plt.ylabel("Frequency")
    plt.xlabel(parameter)
    plt.title(title)
    if(show):
        plt.show()
    if(not show): 
        plt.savefig("1D/stacked/" + parameter + ".png", bbox_inches='tight')
        plt.clf()

# "Shaped" and "Not Stacked" are the same.
def plotCutShaped(dict_of_what, names, parameter, bins = np.arange(0,500,10), lower_lim = 0, 
            upper_lim= np.inf, title="", cm=0, color=None, log=True, show=True):

    n = len(names)
    #colors = plt.cm.Spectral(np.linspace(0,1,n))
    colors = cm(np.linspace(0,1,n))
    for i, name in enumerate(names):
        plt.hist(dict_of_what[name][parameter][np.logical_and(dict_of_what[name][parameter]>lower_lim,
                                                              dict_of_what[name][parameter]<upper_lim)], 
                 bins = bins, density=True,
                 log = log, histtype='step', label = name, color=colors[i])

    plt.legend(bbox_to_anchor=(1, 1))
    plt.ylabel("Frequency")
    plt.xlabel(parameter)
    plt.title(title)
    if(show):
        plt.show()
    if(not show): 
        plt.savefig("1D/shape/" + parameter + ".png", bbox_inches='tight')
        plt.clf()

# Making cuts 
def makeMask(cut_mask, par_list, lower_lim, upper_lim):
    return np.logical_and(cut_mask, np.logical_and(par_list>= lower_lim, par_list<= upper_lim))

def makeCut(dict_of_what, name, parameter, limits):
    if(type(parameter) == str):
        temp = parameter
        parameter = [temp]

    weights = np.array(list(dict_of_what[name]['weight']))

    # cut_mask = np.logical_and(par_list>= lower_lim, par_list<= upper_lim)
    cut_mask = [True for x in weights]

    for i, par in enumerate(parameter):
        par_list = np.array(list(dict_of_what[name][par].fillna(-999)))
        cut_mask = makeMask(cut_mask, par_list, limits[i][0], limits[i][1])
    
    return np.sum(weights[cut_mask])


