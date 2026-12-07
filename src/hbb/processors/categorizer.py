from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import awkward as ak
import dask_awkward as dak
import numpy as np
import xgboost as xgb
from coffea.analysis_tools import PackedSelection, Weights
from coffea.ml_tools import xgboost_wrapper
from hist.dask import Hist

from hbb.corrections import (
    add_btag_weights,
    add_muon_weights,
    add_pdf_weight,
    add_photon_weights,
    add_pileup_weight,
    add_ps_weight,
    add_scalevar,
    add_EWHiggs_weight,
    add_VJets_corrections,
    apply_jerc,
    correct_met,
    correct_muons,
    correct_egm_obj,
    get_jetveto_event,
    lumiMasks,
    mupt_variations,
    egm_variations
)
from hbb.common_vars import norm_preserving_weights
from hbb.jerc_eras import jerc_variations, jes_reducedsources
from hbb.processors.SkimmerABC import SkimmerABC
from hbb.taggers import b_taggers

from .GenSelection import (
    bosonFlavor,
    gen_selection_GJets,
    gen_selection_Hbb,
    gen_selection_V,
    gen_selection_Vg,
    gen_selection_Vg_leptonic,
    getBosons,
)
from .objects import (
    good_ak4jets,
    good_ak8jets,
    good_electrons,
    loose_muons,
    highpt_muons,
    good_photons,
    set_ak4jets,
    set_ak8jets,
    tight_photons,
)

logger = logging.getLogger(__name__)


def update(events, collections):
    """Return a shallow copy of events array with some collections swapped out"""
    out = events
    for name, value in collections.items():
        out = ak.with_field(out, value, name)
    return out


# mapping samples to the appropriate function for doing gen-level selections
gen_selection_dict = {
    "Hto2B": gen_selection_Hbb,
    "Wto2Q-": gen_selection_V,
    "Zto2Q-": gen_selection_V,
    # hadronic V+gamma: V->qq reco + gen & LHE photon (LHEGammaPt = stitching variable)
    "ZGto2QG-": gen_selection_Vg,
    "WGto2QG-": gen_selection_Vg,
    # leptonic V+gamma: photon only (gen & LHE); no hadronic V->qq reco
    "DYGto2LG-": gen_selection_Vg_leptonic,
    "WGtoLNuG-": gen_selection_Vg_leptonic,
    # photon+jets, LHE photon-pT binned (2022/23: GJ_PTG-*, 2024: GJ_Bin-PTG-*)
    "GJ_PTG-": gen_selection_GJets,
    "GJ_Bin-PTG-": gen_selection_GJets,
}


def get_BDT_model(BDT_file: str):
    booster = xgb.Booster()
    booster.load_model(Path.cwd() / BDT_file)
    bdt_features = booster.feature_names
    booster.feature_names = None  # Disable feature name checking
    booster.missing = -999.0  # Set missing value to -999.0

    class xgboost_model(xgboost_wrapper):
        # Define how to prepare awkward arrays for BDT evaluation
        def prepare_awkward(self, events):
            features = []
            for name in bdt_features:
                feat = events[name]
                feat = ak.fill_none(feat, -999.0)
                features.append(feat[:, np.newaxis])
            ret = ak.concatenate(features, axis=1)
            return [], dict(data=ret)

    model = xgboost_model(booster)

    return model


class categorizer(SkimmerABC):
    def __init__(
        self,
        year="2022",
        nano_version="v12",
        xsecs: dict = None,
        systematics=False,
        save_skim=False,
        skim_outpath="",
        evaluate_BDT=True,
        ttbar_category=True,
        btag_eff=False,
        save_skim_nosysts=False,
        syst_variation="nominal",
    ):
        super().__init__()

        self.XSECS = xsecs if xsecs is not None else {}  # in pb

        self._year = year
        self._nano_version = nano_version
        self._systematics = systematics
        self._skip_syst = save_skim_nosysts
        self._syst_variation = syst_variation
        self._save_skim = save_skim
        if self._skip_syst:
            self._save_skim = True
        self._skim_outpath = skim_outpath
        self._evaluate_BDT = evaluate_BDT
        self._ttbar_category = ttbar_category
        self._btag_eff = btag_eff
        self._btagger, self._btag_wp = "btagPNetB", "M"
        if year in ["2024", "2025", "2026"]:
            self._btagger = "btagUParTAK4B"
        self._btag_cut = b_taggers[self._year]["AK4"][self._btagger][self._btag_wp]
        self._mupt_type = "ptcorr"
        self._elept_type = "ptcorr"
        self._phopt_type = "ptcorr"
        if self._evaluate_BDT and self._ttbar_category:
            self.bdt_model = get_BDT_model("src/hbb/data/BatchedBDT_4Cat_22to24_26Nov23_NoQvG_NoParT.json")
        elif self._evaluate_BDT and not self._ttbar_category:
            self.bdt_model = get_BDT_model("src/hbb/data/MultiBDT_3cat_26Jun12.json")

        with Path("src/hbb/muon_triggers.json").open() as f:
            self._muontriggers = json.load(f)

        with Path("src/hbb/egamma_triggers.json").open() as f:
            self._egammatriggers = json.load(f)

        with Path("src/hbb/triggers.json").open() as f:
            self._triggers = json.load(f)

        # https://twiki.cern.ch/twiki/bin/view/CMS/MissingETOptionalFiltersRun2
        with Path("src/hbb/metfilters.json").open() as f:
            self._met_filters = json.load(f)

        self.make_output = lambda: {
            "sumw": {},
            "sumw_pdf": {},
            "sumw_scalevar": {},
            # sums of the common MC weights (no selection) for the norm-preserving variations
            "sumw_normpres": {},
            "cutflow": Hist.new.StrCat([], growth=True, name="region", label="Region")
            .StrCat([], growth=True, name="dataset", label="Dataset")
            .Reg(15, 0, 15, name="cut", label="Cut index")
            .Variable([0, 1, 2, 3, 4], name="genflavor", label="Gen. jet flavor")
            .Weight(),
            "btagWeight": Hist.new.Reg(50, 0, 3, name="val", label="BTag correction").Weight(),
            "skim": {},
        }

        # btag efficiency plots - binning according to:
        # https://btv-wiki.docs.cern.ch/PerformanceCalibration/fixedWPSFRecommendations/#b-tagging-efficiencies-in-simulation
        self.make_btag_output = lambda: (
            Hist.new.StrCat([], growth=True, name="tagger", label="Tagger")
            .Reg(2, 0, 2, name="passWP", label="passWP")
            .Variable([0, 4, 5], name="flavor", label="Jet hadronFlavour")
            .Variable([20, 30, 50, 70, 100, 140, 200, 300, 600, 1000], name="pt", label="Jet pt")
            .Reg(4, 0, 2.5, name="abseta", label="Jet abseta")
            .Weight()
        )

    def process(self, events):
        return {self._syst_variation: self.process_shift(events, self._syst_variation)}

    def add_common_weights(self, weights, events, dataset):
        """
        Add weights that are not region specific
        """

        """
        Add `Up and Down` to total list of energy variations
        Muon Energy: `MuonPTScale and MuonPTResolution` defined in mupt_variations
        Jet Energy: `JES, JER, UES` defined in jerc_variations
        """
        total_variations = ["nominal"]  # only nominal needed for now; restore below for systematics
        # total_variations = (
        #     ["nominal"]
        #     + [f"{var}_{dir}" for var in jerc_variations for dir in ["Up", "Down"]]
        #     + [f"{var}_{dir}" for var in mupt_variations for dir in ["Up", "Down"]]
        # )
        
        """
        run processor for each shift defined in total_variations
        return output as dict {variation: output}
        """
        return {var: self.process_shift(events, var) for var in total_variations}

    def add_weights(
        self, weights, events, dataset, btag_jets, muons=None, photons=None
    ) -> tuple[dict, dict]:
        """Adds weights and variations, saves totals for all norm preserving weights and variations"""
        weights.add("genweight", events.genWeight)

        if not self._skip_syst:
            add_pileup_weight(weights, self._year, events.Pileup.nTrueInt)
            add_ps_weight(weights, events.PSWeight)

            add_EWHiggs_weight(weights, dataset, events.GenPart)
            # TODO: Run 2 corrections currently implemented through preapproval, needs to be fixed by approval

            add_VJets_corrections(weights, dataset, events.GenPart)
            
        return

    def add_region_weights(
        self, region, weights, events, btag_jets=None, muons=None, muon_type="", photons=None
        ):
        """
        Add weights that are region specific, depending on objects queried.
        Weights will be differentiated by "REGION{region}_" , which will be used for sorting in the partial_weight call
        """

        weight_str = f"REGION{region}_"

        btag_SF = ak.ones_like(events.run)
        if not self._skip_syst:
            add_pileup_weight(weights, self._year, events.Pileup.nTrueInt) # b342749 change
            add_ps_weight(weights, events.PSWeight) # b342749 change
            if not self._btag_eff: # and btag_jets is not None: # b342749 change
                btag_SF = add_btag_weights(
                    weights, btag_jets, self._btagger, self._btag_wp, self._year, alt_str=weight_str
                )

            if muons is not None:
                add_muon_weights(weights, self._year, muons, self._mupt_type, muon_type, alt_str=weight_str)

            if photons is not None:
                add_photon_weights(weights, self._year, photons, alt_str=weight_str)

        return btag_SF

    def get_weight_dict(self, events, region, weights, dataset, output) -> tuple[dict, dict]:
        """
        Calculate the partial weights and the systematic variations for specified region.
        Saved to dictionary to be output in skim files.
        """

        pdf_dict, scalevar_3_dict, scalevar_7_dict = {}, {}, {}
        if not self._skip_syst:
            # Saving variations and sums in the output vector for signal datasets
            flag_syst = ("Hto2B" in dataset) or ("Hto2C" in dataset) or ("VBFZto" in dataset)
            if flag_syst:
                pdf_dict = add_pdf_weight(events.genWeight, events.LHEPdfWeight, output)
                scalevar_3_dict = add_scalevar(events.genWeight, events.LHEScaleWeight, output, structure = "3pt")
                scalevar_7_dict = add_scalevar(events.genWeight, events.LHEScaleWeight, output, structure = "7pt")

        #Sort the region specific weights
        include_weights = []
        for weight_key in weights._weights.keys():
            if "REGION" in weight_key:
                if region in weight_key:
                    include_weights.append(weight_key)
            else:
                include_weights.append(weight_key)
        print(weights, weights._weights.keys())
        print(include_weights)
        logger.debug("weights", extra=weights._weights.keys())
        # dictionary of all weights and variations
        weights_dict = {}
        # dictionary of total # events for norm preserving variations for normalization in postprocessing
        totals_dict = {}

        # nominal
        weights_dict["weight"] = weights.partial_weight(include=include_weights)

        # systematics
        for systematic in weights.variations:
            if "REGION" in systematic:
                if region in systematic:
                    syst_dict = systematic.replace(f"REGION{region}_", "")
                    weights_dict[syst_dict] = weights.partial_weight(include=include_weights, modifier=systematic)
            else:
                weights_dict[systematic] = weights.partial_weight(include=include_weights, modifier=systematic)

        ###################### Normalization (Step 1) ######################
        # strip the year from the dataset name
        dataset_no_year = dataset.replace(f"{self._year}_", "")
        weight_norm = self.get_dataset_norm(self._year, dataset_no_year)
        # normalize all the weights to xsec, needs to be divided by totals in Step 2 in post-processing
        for key, val in weights_dict.items():
            weights_dict[key] = val * weight_norm


        for weight in include_weights:
            weights_dict[f"weight_nonorm_{weight.replace(f'REGION{region}_', '')}"] = weights.partial_weight(include=[weight])

        for weight in include_weights:
            include_copy = include_weights.copy()
            include_copy.remove(weight)
            # weights_dict[f"weight_nonorm_WITHOUT_{weight.replace(f'REGION{region}_', '')}"] = weights.partial_weight(include=include_copy)
            if include_copy:
                weights_dict[f"weight_nonorm_WITHOUT_{weight.replace(f'REGION{region}_', '')}"] = weights.partial_weight(include=include_copy)
            else:
                weights_dict[f"weight_nonorm_WITHOUT_{weight.replace(f'REGION{region}_', '')}"] = weights.partial_weight(include='genweight')
        # save the unnormalized weight, to confirm that it's been normalized in post-processing
        weights_dict["weight_noxsec"] = weights.partial_weight(include=include_weights)

        weights_dict_out = {**weights_dict, **pdf_dict, **scalevar_3_dict, **scalevar_7_dict}

        return weights_dict_out, totals_dict

    def process_shift(self, events, shift_name):

        dataset = events.metadata["dataset"]
        isRealData = not hasattr(events, "genWeight")
        selection = PackedSelection(dtype="uint64")
        output = self.make_output() if not self._btag_eff else self.make_btag_output()
        weights = Weights(None, storeIndividual=True)
        if shift_name == "nominal" and not isRealData and not self._btag_eff:
            output["sumw"][dataset] = ak.sum(events.genWeight)

        trigger = ak.values_astype(ak.zeros_like(events.run), bool)
        for t in self._triggers[self._year]:
            if t in events.HLT.fields:
                trigger = trigger | events.HLT[t]
        selection.add("trigger", trigger)
        del trigger

        if isRealData:
            selection.add("lumimask", lumiMasks[self._year[:4]](events.run, events.luminosityBlock))
        else:
            selection.add("lumimask", ak.values_astype(ak.ones_like(events.run), bool))

        trigger = ak.values_astype(ak.zeros_like(events.run), bool)
        for t in self._muontriggers[self._year]:
            if t in events.HLT.fields:
                trigger = trigger | events.HLT[t]
        selection.add("muontrigger", trigger)
        del trigger

        trigger = ak.values_astype(ak.zeros_like(events.run), bool)
        for t in self._egammatriggers[self._year]:
            if t in events.HLT.fields:
                trigger = trigger | events.HLT[t]
        selection.add("egammatrigger", trigger)
        del trigger

        metfilter = ak.values_astype(ak.ones_like(events.run), bool)
        for flag in self._met_filters[self._year]["data" if isRealData else "mc"]:
            if flag in events.Flag.fields:
                metfilter = metfilter & events.Flag[flag]
        selection.add("metfilter", metfilter)
        del metfilter

        fatjets = set_ak8jets(
            events.FatJet, isRealData, self._year, self._nano_version, events.Rho.fixedGridRhoFastjetAll, events.run
        )
        jets = set_ak4jets(
            events.Jet, isRealData, self._year, self._nano_version, events.Rho.fixedGridRhoFastjetAll, events.run
        )

        if self._nano_version == "v14_private" or self._nano_version == "v15":
            # subjets in PFNano reprocessing break the fatjet jercs for whatever reason
            keep_fields = [
                f
                for f in fatjets.fields
                if (
                    ("nConstituents" not in f)
                    and ("IdxG" not in f)
                    and ("Idx1G" not in f)
                    and ("Idx2G" not in f)
                )
            ]

            fatjets = ak.zip(
                {f: fatjets[f] for f in keep_fields}, with_name="FatJet", behavior=fatjets.behavior
            )
        met = events.PuppiMET
        # Apply jerc corrections to jets, fatjets, and met collections
        if not self._skip_syst:
            jets = apply_jerc(jets, "AK4", self._year, isRealData)
            fatjets = apply_jerc(fatjets, "AK8", self._year, isRealData)
            met = correct_met(met, jets, events.RawPuppiMET, events.CorrT1METJet, events.Rho.fixedGridRhoFastjetAll, self._year)  # PuppiMET Recommended for Run3

        # Select jets, fatjets, and met collections according to jerc variation shift
        if shift_name != "nominal" and not any(obj in shift_name for obj in ["Muon", "Electron", "Photon"]):
            var, direction = shift_name.rsplit("_", 1)
            attr = var if "JES_" in var else jerc_variations[var]
            # shifts are labelled by calendar year (correlated across eras); JSON sources are per era (e.g. _2023BPix)
            if "JES_" in var and var.endswith(f"_{self._year[:4]}"):
                attr = var[: -len(self._year[:4])] + self._year
            if any(ij in var for ij in ["JES", "JER"]):
                jets = getattr(getattr(jets, attr), direction.lower())
                fatjets = getattr(getattr(fatjets, attr), direction.lower())
                met = getattr(getattr(met, attr), direction.lower())
            elif var == "UES":
                met = getattr(getattr(met, attr), direction.lower())

        goodfatjets = good_ak8jets(fatjets)
        goodjets = good_ak4jets(jets, self._year)
        
        bc_jets = jets[
            (jets.pt > 50)
            & (jets.eta > -0.5) & (jets.eta < -0.1)
            & (jets.phi > -2.1) & (jets.phi < -1.8)
            & (jets.neEmEF > 0.9) & (jets.chEmEF > 0.9)
            & (jets.delta_phi(met) > 2.9)
        ]
        selection.add(
            "badcrystal",
            ~(isRealData & (events.run >= 362433) & (events.run <= 367144)
            & (met.pt > 100) & (ak.num(bc_jets, axis=1) > 0))
        )

        cut_jetveto = get_jetveto_event(jets, self._year)
        selection.add("ak4jetveto", cut_jetveto)

        selection.add("1FJ", ak.num(goodfatjets, axis=1) == 1)
        selection.add("2FJ", ak.num(goodfatjets, axis=1) == 2)
        selection.add("not2FJ", ak.num(goodfatjets, axis=1) != 2)

        if "v12" in self._nano_version:
            xbbfatjets = goodfatjets[ak.argsort(goodfatjets.pnetXbbXcc, axis=1, ascending=False)]
        else:
            xbbfatjets = goodfatjets[ak.argsort(goodfatjets.ParTPXbbXcc, axis=1, ascending=False)]

        candidatejet = ak.firsts(xbbfatjets[:, 0:1])
        
        leftover_jets = xbbfatjets[:, 1:]
        leftover_jets_bypt = leftover_jets[ak.argsort(leftover_jets.pt, axis=1, ascending=False)]
        
        subleadingjet = ak.firsts(leftover_jets_bypt[:, 0:1])

        selection.add(
            "minjetkin",
            (candidatejet.pt >= 300) & (candidatejet.pt < 1200)
            & (abs(candidatejet.eta) < 2.5),
        )

        selection.add(
            "minjetkin_zgamma",
            (candidatejet.pt >= 200)  # Loosened pt cut
            & (candidatejet.pt < 1200)
            & (candidatejet.msd >= 0.0)  # Loosened msd cut
            & (candidatejet.msd < 201.0)
            & (abs(candidatejet.eta) < 2.5),
        )

        selection.add("particleNetXbbpass", (candidatejet.particleNet_XbbVsQCD >= 0.5))

        # only consider 4 AK4 jets leading in pT to be consistent with old framework
        jets = goodjets[:, :4]
        dphi = abs(jets.delta_phi(candidatejet))
        dR = jets.delta_r(candidatejet)
        ak4_opphem_ak8 = jets[dphi > np.pi / 2]
        ak4_outside_ak8 = jets[dR > 0.8]
        ak4_outside_ak8_medB = jets[(dR > 0.8) & (getattr(jets, self._btagger) > self._btag_cut)]

        # ak4 closest to ak8
        ak4_closest_ak8 = ak.firsts(
            ak4_outside_ak8[ak.argmin(ak4_outside_ak8.delta_r(candidatejet), axis=1, keepdims=True)]
        )

        selection.add(
            "antiak4btagMediumOppHem",
            ak.max(getattr(ak4_opphem_ak8, self._btagger), axis=1, mask_identity=False)
            < self._btag_cut,
        )
        selection.add(
            "antiak4btagMedium",
            ak.max(getattr(ak4_outside_ak8, self._btagger), axis=1, mask_identity=False)
            < self._btag_cut,
        )
        selection.add(
            "ak4btagMedium08",
            ak.max(getattr(ak4_outside_ak8, self._btagger), axis=1, mask_identity=False)
            > self._btag_cut,
        )

        selection.add("lowmet", met.pt < 140.0)

        # VBF specific variables
        jet1_away = ak.firsts(ak4_outside_ak8[:, 0:1])
        jet2_away = ak.firsts(ak4_outside_ak8[:, 1:2])
        jet3_away = ak.firsts(ak4_outside_ak8[:, 2:3])
        jet4_away = ak.firsts(ak4_outside_ak8[:, 3:4])

        vbf_deta = abs(jet1_away.eta - jet2_away.eta)
        vbf_mjj = (jet1_away + jet2_away).mass
        vbf_deta = ak.fill_none(vbf_deta, -999.0)
        vbf_mjj = ak.fill_none(vbf_mjj, -999.0)

        isvbf = (vbf_deta > 3.5) & (vbf_mjj > 1000)
        isvbf = ak.fill_none(isvbf, False)
        isnotvbf = ak.fill_none(~isvbf, True)

        selection.add("isvbf", isvbf)
        selection.add("notvbf", isnotvbf)

        muons = correct_muons(events.Muon, events, self._year, isRealData)
        if shift_name != "nominal" and "Muon" in shift_name:
            var, direction = shift_name.split("_")
            self._mupt_type = f"{mupt_variations[var]}_{direction.lower()}"

        loosemuon = loose_muons(muons, self._mupt_type)
        highptmuon = highpt_muons(muons, self._mupt_type)
        nmuons = ak.num(loosemuon, axis=1)
        ttbarmuon = ak.firsts(loosemuon)
        leadingmuon = loosemuon[:, :1]
        ttbarmuon_sf = leadingmuon[getattr(leadingmuon, self._mupt_type) > 55.0]
        # low pt muons break sf (lower bound 15GeV)
        # ak.firsts records array breaks the evaluator also, the inverse breaks selection.add
            # TODO figure this out later

        zmm_muons = highptmuon[:, :2]   #Collection to pass for sfs
        zmm_lead = ak.firsts(zmm_muons[:, 0:1])
        zmm_sublead = ak.firsts(zmm_muons[:, 1:2])
        nmuons_zmm = ak.num(highptmuon, axis=1)

        zmm_mll = (zmm_lead + zmm_sublead).mass
        zmm_charge = zmm_lead.charge * zmm_sublead.charge   # >0 same sign, <0 opp sign
        zmm_pt = getattr(zmm_lead, self._mupt_type) + getattr(zmm_sublead, self._mupt_type)

        dR_leadm = goodfatjets.delta_r(zmm_lead)
        dR_subleadm = goodfatjets.delta_r(zmm_sublead)
        ak8_outside_dimuon = goodfatjets[(dR_leadm > 0.8) & (dR_subleadm > 0.8)]
        nak8_zmm = ak.num(ak8_outside_dimuon, axis=1)

        electrons = correct_egm_obj(events.Electron, "electron", self._year, isRealData, self._nano_version, events.run)
        if shift_name != "nominal" and "Electron" in shift_name:
            var, dir_in = shift_name.split("_")
            direction = "dn" if dir_in.lower() == "down" else "up"
            self._elept_type = f"{egm_variations[var]}_{direction.lower()}"
            self._elemass_type = f"{egm_variations[var]}_{direction.lower()}"
        goodelectron = good_electrons(electrons, self._elept_type)
        nelectrons = ak.num(goodelectron, axis=1)

        selection.add("noleptons", (nmuons == 0) & (nelectrons == 0))
        selection.add("noelectrons", (nelectrons == 0))
        selection.add("onemuon", (nmuons == 1) & (nelectrons == 0))
        selection.add("twoloosemuon", (nmuons == 2) & (nelectrons == 0))
        selection.add("twomuon_zmm", (nmuons_zmm == 2) & (nelectrons == 0))
        selection.add(
            "muonkin_leadzmm", (getattr(zmm_lead, self._mupt_type) > 60.0)
        )
        selection.add(
            "muonpairkin_zmm", (zmm_mll >= 80) & (zmm_mll <= 100) & (zmm_charge < 0) & (zmm_pt > 300)
        )

        selection.add(
            "muonkin", (getattr(ttbarmuon, self._mupt_type) > 55.0) & (abs(ttbarmuon.eta) < 2.1)
        )
        selection.add("muonDphiAK8", abs(ttbarmuon.delta_phi(candidatejet)) > 2 * np.pi / 3)

        photons = correct_egm_obj(events.Photon, "photon", self._year, isRealData, self._nano_version, events.run)
        if shift_name != "nominal" and "Photon" in shift_name:
            var, dir_in = shift_name.split("_")
            direction = "dn" if dir_in.lower() == "down" else "up"
            self._phopt_type = f"{egm_variations[var]}_{direction.lower()}"
            self._phomass_type = f"{egm_variations[var]}_{direction.lower()}"
        goodphotons = good_photons(photons, self._phopt_type)
        nphotons = ak.num(goodphotons, axis=1)

        ntightphotons = ak.num(tight_photons(photons, self._phopt_type), axis=1)
        vgammaphoton = ak.firsts(tight_photons(photons, self._phopt_type))

        selection.add("onephoton", (nphotons == 1))
        selection.add("atleastonephoton", (ntightphotons >= 1))
        selection.add("passphotonveto", (nphotons == 0))

        if self._evaluate_BDT:
            #BDT requires a mapping of year to float
            year2era = { 
                '2022':2022, 
                '2022EE':2022.5, 
                '2023':2023, 
                '2023BPix':2023.5,
                '2024':2024,
                # BDT trained on 2022-2024: evaluate 2025/2026 as 2024, matching the shared 2024 MC
                '2025':2024,
                '2026':2024,
            }

            # Construct BDT input
            bdt_ak_array = {
                "nFatJet": ak.num(goodfatjets, axis=1),
                "nJet": ak.num(goodjets, axis=1),
                "FatJet0_phi": candidatejet.phi,
                "FatJet0_eta": candidatejet.eta,
                "FatJet0_n2b1": candidatejet.n2b1,
                "FatJet0_n3b1": candidatejet.n3b1,
                "FatJet1_n2b1": subleadingjet.n2b1,
                "FatJet1_n3b1": subleadingjet.n3b1,
                "FatJet1_pt": subleadingjet.pt,
                "FatJet1_phi": subleadingjet.phi,
                "FatJet1_eta": subleadingjet.eta,
                "FatJet1_msd": subleadingjet.msd,
                "VBFPair_mjj": vbf_mjj,
                "VBFPair_deta": vbf_deta,
                "Jet0_pt": jet1_away.pt,
                "Jet0_eta": jet1_away.eta,
                "Jet0_phi": jet1_away.phi,
                "Jet0_mass": jet1_away.mass,
                "Jet1_pt": jet2_away.pt,
                "Jet1_eta": jet2_away.eta,
                "Jet1_phi": jet2_away.phi,
                "Jet1_mass": jet2_away.mass,
                "Jet2_pt": jet3_away.pt,
                "Jet2_eta": jet3_away.eta,
                "Jet2_phi": jet3_away.phi,
                "Jet2_mass": jet3_away.mass,
                "Jet3_pt": jet4_away.pt,
                "Jet3_eta": jet4_away.eta,
                "Jet3_phi": jet4_away.phi,
                "Jet3_mass": jet4_away.mass,
                "JetClosestFatJet0_pt": ak4_closest_ak8.pt,
                "JetClosestFatJet0_eta": ak4_closest_ak8.eta,
                "JetClosestFatJet0_phi": ak4_closest_ak8.phi,
                "JetClosestFatJet0_mass": ak4_closest_ak8.mass,
                "JetClosestFatJet0_dR": ak4_closest_ak8.delta_r(candidatejet),
                "JetClosestFatJet0_dijetMass": (ak4_closest_ak8 + candidatejet).mass,
                "nJet_outsideFatJet0": ak.num(ak4_opphem_ak8, axis=1),
                "nJet_opphemFatJet0": ak.num(ak4_outside_ak8, axis=1),
                "era": ak.ones_like(events.run) * year2era[self._year],
            }
            bdt_input = ak.zip(bdt_ak_array, depth_limit=1)

            # Evaluate BDT
            bdt_model = self.bdt_model
            bdt_scores = bdt_model(bdt_input)
            # print("BDT scores:", bdt_scores[:,0])

            # assign scores to selections
            if self._ttbar_category:
                # Define BDT working points for each category. To be optimized!
                WP_dict = {
                    'vbf':0.5, #0
                    'vh':0.5, #1
                    'ggf':0.2, #2
                    'ttbar':0.3, #3
                }
                selection.add("BDTisVBF", (bdt_scores[:,0] > WP_dict['vbf']) & (bdt_scores[:,1] < WP_dict['vh']) & (bdt_scores[:,2] < WP_dict['ggf']) & (bdt_scores[:,3] < WP_dict['ttbar']))
                selection.add("BDTisVH", (bdt_scores[:,1] > WP_dict['vh']) & (bdt_scores[:,0] < WP_dict['vbf']) & (bdt_scores[:,2] < WP_dict['ggf']) & (bdt_scores[:,3] < WP_dict['ttbar']))
                selection.add("BDTisggF", (bdt_scores[:,2] > WP_dict['ggf']) & (bdt_scores[:,0] < WP_dict['vbf']) & (bdt_scores[:,1] < WP_dict['vh']) & (bdt_scores[:,3] < WP_dict['ttbar']))
                selection.add("BDTisTTbar", (bdt_scores[:,3] > WP_dict['ttbar']) & (bdt_scores[:,0] < WP_dict['vbf']) & (bdt_scores[:,1] < WP_dict['vh']) & (bdt_scores[:,2] < WP_dict['ggf']))
            else:
                selection.add("BDTisVBF", (bdt_scores == 0))
                selection.add("BDTisVH", (bdt_scores == 1))
                selection.add("BDTisggF", (bdt_scores == 2))

        gen_variables = {}
        btag_SF = ak.ones_like(events.run)
        if isRealData:
            genflavor = ak.zeros_like(candidatejet.pt)
            genBosonPt = ak.zeros_like(candidatejet.pt)
            genflavor_V = ak.zeros_like(candidatejet.pt)
            genBosonPt_V = ak.zeros_like(candidatejet.pt)
        else:

            self.add_common_weights(weights, events, dataset)
            if shift_name == "nominal" and not self._skip_syst:
                # Before any selection: sum of the common weights (genweight, pileup, PS, ...) for
                # the nominal and for each up/down of the norm-preserving weights, so that each
                # variation can be renormalised to the nominal total in post-processing.
                output["sumw_normpres"]["nominal"] = ak.sum(weights.weight())
                for name in norm_preserving_weights:
                    for direction in ("Up", "Down"):
                        modifier = f"{name}{direction}"
                        if modifier in weights.variations:
                            output["sumw_normpres"][modifier] = ak.sum(weights.weight(modifier=modifier))
            # signal regions
            btag_SF = self.add_region_weights(
                "signal", weights, events, btag_jets=ak4_outside_ak8
            )
            # muon region
            btag_SF_mu = self.add_region_weights(
                "control-tt", weights, events, btag_jets=ak4_outside_ak8, muons=ttbarmuon_sf, muon_type="loose"
            )
            # gamma region
            btag_SF_gamma = self.add_region_weights(
                "control-zgamma", weights, events, btag_jets=ak4_outside_ak8, photons=vgammaphoton
            )
            # zmumu muon region 
            btag_SF_zmm = self.add_region_weights(
                "control-zmumu", weights, events, muons=zmm_muons, muon_type="highpt"
            )
            
            weights_dict, totals_temp = self.get_weight_dict(events, "signal", weights, dataset, output)
            weights_dict_mu, totals_temp_mu = self.get_weight_dict(events, "control-tt", weights, dataset, output)
            weights_dict_gamma, totals_temp_gamma = self.get_weight_dict(events, "control-zgamma", weights, dataset, output)
            weights_dict_zmm, totals_temp_zmm = self.get_weight_dict(events, "control-zmumu", weights, dataset, output)

            for d, gen_func in gen_selection_dict.items():
                if d in dataset:
                    # match goodfatjets
                    gen_variables = gen_func(events, goodfatjets)

            bosons = getBosons(events.GenPart)
            matchedBoson = candidatejet.nearest(bosons, axis=None, threshold=0.8)
            matchedBoson_V = subleadingjet.nearest(bosons, axis=None, threshold=0.8)
            
            match_mask = (abs(candidatejet.pt - matchedBoson.pt) / matchedBoson.pt < 0.5) & (
                abs(candidatejet.msd - matchedBoson.mass) / matchedBoson.mass < 0.3
            )
            match_mask_V = (abs(subleadingjet.pt - matchedBoson_V.pt) / matchedBoson_V.pt < 0.5) & (
                abs(subleadingjet.msd - matchedBoson_V.mass) / matchedBoson_V.mass < 0.3
            )
            
            selmatchedBoson = ak.mask(matchedBoson, match_mask)
            selmatchedBoson_V = ak.mask(matchedBoson_V, match_mask_V)
            
            genflavor = bosonFlavor(selmatchedBoson)
            genflavor_V = bosonFlavor(selmatchedBoson_V)
            
            genBosonPt = ak.fill_none(selmatchedBoson.pt, 0)
            genBosonPt_V = ak.fill_none(selmatchedBoson_V.pt, 0)

        # softdrop mass, 0 for genflavor == 0
        msd_matched = candidatejet.msd * (genflavor > 0) + candidatejet.msd * (genflavor == 0)
        msd_matched_V = subleadingjet.msd * (genflavor_V > 0) + subleadingjet.msd * (genflavor_V == 0)
        
        signal_all = [
                "trigger",
                "lumimask",
                "metfilter",
                "badcrystal",
                "ak4jetveto",
                "minjetkin",
                "antiak4btagMedium",
                "lowmet",
                "noleptons",
            ]

        regions = {
            # "signal-all": signal_all.copy(),
            # "signal-ggf": signal_all.copy() + ["notvbf", "not2FJ"],
            # "signal-vh": signal_all.copy() + ["notvbf", "2FJ"],
<<<<<<< HEAD
            # "signal-vbf": signal_all.copy() + ["isvbf"],
            # "ttbar": [
=======
            # "signal-vbf": signal_all.copy() + ["isvbf"],           
            "ttbar": [    
                "muontrigger",
                "lumimask",
                "noelectrons",
                "onemuon",
                "1FJ"
            ],
            "ttbar-extra": [
                "muontrigger",
                "lumimask",
                "noelectrons",
                "onemuon",
                "1FJ",
                "muonkin",
                "muonDphiAK8",
                # "minjetkin"                
            ],            
            # "control-tt": [
>>>>>>> 679da95 (Changed categorizer.py pars, incl. sumW)
            #     "muontrigger",
            #     "lumimask",
            #     "noleptons",
            #     "onemuon",
            #     "1FJ"
            # ],
            # "ttbar-extra": [
            #     "muontrigger",
            #     "lumimask",
            #     "noleptons",
            #     "onemuon",
            #     "1FJ",
            #     "muonkin",
            #     "muonDphiAK8",           
            # ],
            "control-tt": [
                "muontrigger",
                "lumimask",
                "metfilter",
                "badcrystal",
                "ak4jetveto",
                "minjetkin",
                "ak4btagMedium08",
                "onemuon",
                "muonkin",
                "muonDphiAK8",
            ],
            # "control-zgamma": [
            #     "egammatrigger",
            #     "lumimask",
            #     "metfilter",
            #     "badcrystal",
            #     "minjetkin_zgamma",
            #     "atleastonephoton",
            #     "antiak4btagMedium",
            # ],
            # "control-zmumu": [
            #     "muontrigger",
            #     "lumimask",
            #     "metfilter",
            #     "badcrystal",
            #     "twoloosemuon",
            #     "twomuon_zmm",
            #     "muonkin_leadzmm",
            #     "muonpairkin_zmm",
            # ],
        }
        if self._evaluate_BDT:
            #replace orthogonality cuts with BDT score
            regions.update(
                {
                    "signal-ggf-BDT": [x for x in regions["signal-ggf"] if x not in ["notvbf", "not2FJ"]] + ["BDTisggF"],
                    "signal-vh-BDT": [x for x in regions["signal-vh"] if x not in ["notvbf", "2FJ"]] + ["BDTisVH"],
                    "signal-vbf-BDT": [x for x in regions["signal-vbf"] if x not in ["isvbf"]] + ["BDTisVBF"],
                }
            )
            if self._ttbar_category:
                regions.update(
                    {"signal-ttbar-BDT": signal_all.copy() + ["BDTisTTbar"]}
                )

        btag_eff_cuts = [x for x in signal_all if x not in ["antiak4btagMedium", "antiak4btagMediumOppHem", "ak4btagMedium08"]]

        tic = time.time()

        nominal_weight = ak.ones_like(events.run) if isRealData else weights_dict["weight"]
        gen_weight = ak.ones_like(events.run) if isRealData else events.genWeight
        # sum_w = -999 if isRealData else ak.sum(events.genWeight)

        egamma_trigger_booleans = {}
        for t in self._egammatriggers[self._year]:
            if t in events.HLT.fields:
                egamma_trigger_booleans[t] = events.HLT[t]
            else:
                egamma_trigger_booleans[t] = ak.values_astype(ak.zeros_like(events.run), bool)

        jetmet_trigger_booleans = {}
        for t in self._triggers[self._year]:
            if t in events.HLT.fields:
                jetmet_trigger_booleans[t] = events.HLT[t]
            else:
                jetmet_trigger_booleans[t] = ak.values_astype(ak.zeros_like(events.run), bool)

        if self._btag_eff:
            cut = selection.all(*btag_eff_cuts)
            flat_gj = ak.flatten(goodjets)

            output.fill(
                tagger=self._btagger,
                abseta=self.normalize(abs(flat_gj.eta), cut),
                pt=self.normalize(flat_gj.pt, cut),
                flavor=self.normalize(flat_gj.hadronFlavour, cut),
                passWP=self.normalize(getattr(flat_gj, self._btagger) > self._btag_cut, cut),
            )
            return output

        output_array = None
        if self._save_skim:

            output_array = {
                "GenBoson_pt": genBosonPt,
                "GenFlavor": genflavor,
                "GenBoson_V_pt": genBosonPt_V,
                "GenFlavor_V": genflavor_V,
                "nFatJet": ak.num(goodfatjets, axis=1),
                "nJet": ak.num(goodjets, axis=1),
                "nJet_outsideFatJet0": ak.num(ak4_opphem_ak8, axis=1),
                "nJet_opphemFatJet0": ak.num(ak4_outside_ak8, axis=1),
                "nJet_outsideFatJet0_medBtag": ak.num(ak4_outside_ak8_medB, axis=1),
                "FatJet0_pt": candidatejet.pt,
                "FatJet0_phi": candidatejet.phi,
                "FatJet0_eta": candidatejet.eta,
                "FatJet0_msd": candidatejet.msd,
                "FatJet0_msd_rho": candidatejet.qcdrho,
                "FatJet0_msdmatched": msd_matched,
                "FatJet0_n2b1": candidatejet.n2b1,
                "FatJet0_n3b1": candidatejet.n3b1,
                "FatJet1_n2b1": subleadingjet.n2b1,
                "FatJet1_n3b1": subleadingjet.n3b1,
                # "FatJet0_pnetMass": candidatejet.pnetmass,
                # "FatJet0_pnetTXbb": candidatejet.particleNet_XbbVsQCD,
                # "FatJet0_pnetTXcc": candidatejet.particleNet_XccVsQCD,
                # "FatJet0_pnetTXqq": candidatejet.particleNet_XqqVsQCD,
                # "FatJet0_pnetTXgg": candidatejet.particleNet_XggVsQCD,
                # "FatJet0_pnetTQCD": candidatejet.particleNet_QCD,
                # "FatJet0_pnetXbbXcc": candidatejet.pnetXbbXcc,
                "FatJet1_pt": subleadingjet.pt,
                "FatJet1_phi": subleadingjet.phi,
                "FatJet1_eta": subleadingjet.eta,
                "FatJet1_msd": subleadingjet.msd,
                # "FatJet1_msdmatched": msd_matched_V,
                # "FatJet1_msd_rho": subleadingjet.qcdrho,
                # "FatJet1_pnetMass": subleadingjet.pnetmass,
                # "FatJet1_pnetTXbb": subleadingjet.particleNet_XbbVsQCD,
                # "FatJet1_pnetTXcc": subleadingjet.particleNet_XccVsQCD,
                # "FatJet1_pnetTXqq": subleadingjet.particleNet_XqqVsQCD,
                # "FatJet1_pnetTXgg": subleadingjet.particleNet_XggVsQCD,
                "VBFPair_mjj": vbf_mjj,
                "VBFPair_deta": vbf_deta,
                "Photon0_pt": (getattr(vgammaphoton, self._phopt_type)),
                "Photon0_phi": vgammaphoton.phi,
                "Photon0_eta": vgammaphoton.eta,
                "Muon0_pt": (getattr(ttbarmuon, self._mupt_type)),
                "Muon0_eta": ttbarmuon.eta,
                "Muon0_phi": ttbarmuon.phi,
                "Muon0_charge": ttbarmuon.charge,
                "MET": met.pt,
                "weight": nominal_weight,
                # "genWeight": gen_weight,
                # "sumW": sum_w,
                # **gen_variables,
                # **egamma_trigger_booleans,
                # **jetmet_trigger_booleans,
            }

            # event ids for 2024 MC only: used to split the 2024 MC between 2024 and 2025/2026 in post-processing
            if not isRealData and self._year == "2024":
                output_array["run"] = events.run
                output_array["luminosityBlock"] = events.luminosityBlock
                output_array["event"] = events.event
            if self._evaluate_BDT:
                output_array.update({"BDT_score": bdt_scores})

            output_array_zmm = {
                "Zmm_MuonLead_pt": (getattr(zmm_lead, self._mupt_type)),
                "Zmm_MuonLead_eta": zmm_lead.eta,
                "Zmm_MuonLead_phi": zmm_lead.phi,
                "Zmm_MuonLead_charge": zmm_lead.charge,

                "Zmm_MuonSublead_pt": (getattr(zmm_sublead, self._mupt_type)),
                "Zmm_MuonSubLead_eta": zmm_sublead.eta,
                "Zmm_MuonSubLead_phi": zmm_sublead.phi,
                "Zmm_MuonSubLead_charge": zmm_sublead.charge,

                "Zmm_MuonPair_mll": zmm_mll,
                "Zmm_MuonPair_pt": zmm_pt,

                "Zmm_nak8": nak8_zmm,
                "Zmm_ntightPhotons": ntightphotons,
            }

            # reduced output array for energy variation shift
            energy_var_array = {
                "GenBoson_pt": genBosonPt,
                "GenFlavor": genflavor,
                "FatJet0_pt": candidatejet.pt,
                "FatJet0_msd": candidatejet.msd,
                "FatJet0_msdmatched": msd_matched,
                "FatJet0_msd_rho": candidatejet.qcdrho,
                "FatJet0_pnetTXbb": candidatejet.particleNet_XbbVsQCD,
                "FatJet0_pnetTXcc": candidatejet.particleNet_XccVsQCD,
                "FatJet0_pnetXbbXcc": candidatejet.pnetXbbXcc,
                "VBFPair_mjj": vbf_mjj,
                "weight": nominal_weight,
                "genWeight": gen_weight,
            }

            if "v12" not in self._nano_version:
                parT_array = {
                    "FatJet0_ParTPQCD": candidatejet.ParTPQCD,
                    "FatJet0_ParTPXbb": candidatejet.ParTPXbb,
                    "FatJet0_ParTPXcc": candidatejet.ParTPXcc,
                    "FatJet0_ParTPXqq": candidatejet.ParTPXqq,
                    "FatJet0_ParTPXcs": candidatejet.ParTPXcs,
                    "FatJet0_ParTPXbbVsQCD": candidatejet.ParTPXbbVsQCD,
                    "FatJet0_ParTPXccVsQCD": candidatejet.ParTPXccVsQCD,
                    "FatJet0_ParTPXbbXcc": candidatejet.ParTPXbbXcc,
                    "FatJet0_ParTPTopbWq": candidatejet.ParTPTopbWq,
                    "FatJet0_ParTPTopbWqq": candidatejet.ParTPTopbWqq,
                    "FatJet0_ParTmassGeneric_rho": candidatejet.ParTmassGeneric_rho,
                    "FatJet0_ParTmassX2p_rho": candidatejet.ParTmassX2p_rho,
                    "FatJet0_ParTmassGeneric": candidatejet.ParTmassGeneric,
                    "FatJet0_ParTmassX2p": candidatejet.ParTmassX2p,
                    "FatJet1_ParTPQCD": subleadingjet.ParTPQCD,
                    "FatJet1_ParTPXbb": subleadingjet.ParTPXbb,
                    "FatJet1_ParTPXcc": subleadingjet.ParTPXcc,
                    "FatJet1_ParTPXqq": subleadingjet.ParTPXqq,
                    "FatJet1_ParTPXcs": subleadingjet.ParTPXcs,
                    "FatJet1_ParTPXbbVsQCD": subleadingjet.ParTPXbbVsQCD,
                    "FatJet1_ParTPXccVsQCD": subleadingjet.ParTPXccVsQCD,
                    "FatJet1_ParTPXbbXcc": subleadingjet.ParTPXbbXcc,
                    "FatJet1_ParTPTopbWq": subleadingjet.ParTPTopbWq,
                    "FatJet1_ParTPTopbWqq": subleadingjet.ParTPTopbWqq,
                    "FatJet1_ParTmassGeneric": subleadingjet.ParTmassGeneric,
                    "FatJet1_ParTmassX2p": subleadingjet.ParTmassX2p,
                    "FatJet1_ParTmassGeneric_rho": subleadingjet.ParTmassGeneric_rho,
                    "FatJet1_ParTmassX2p_rho": subleadingjet.ParTmassX2p_rho,
                }
                output_array = {**output_array, **parT_array}

                energy_var_array_parT = {
                    "FatJet0_ParTPXbbVsQCD": candidatejet.ParTPXbbVsQCD,
                    "FatJet0_ParTPXccVsQCD": candidatejet.ParTPXccVsQCD,
                    "FatJet0_ParTPXbbXcc": candidatejet.ParTPXbbXcc,
                    "FatJet0_ParTmassGeneric": candidatejet.ParTmassGeneric,
                    "FatJet0_ParTmassX2p": candidatejet.ParTmassX2p,
                    "FatJet0_ParTmassGeneric_rho": candidatejet.ParTmassGeneric_rho,
                    "FatJet0_ParTmassX2p_rho": candidatejet.ParTmassX2p_rho,
                }
                energy_var_array = {**energy_var_array, **energy_var_array_parT}

            # extra variables for big array
            output_array_extra = {
                # AK4 Jets away from FatJet0
                "Jet0_pt": jet1_away.pt,
                "Jet0_eta": jet1_away.eta,
                "Jet0_phi": jet1_away.phi,
                "Jet0_mass": jet1_away.mass,
                # "Jet0_btagPNetB": jet1_away.btagPNetB,
                # "Jet0_btagPNetCvB": jet1_away.btagPNetCvB,
                # "Jet0_btagPNetCvL": jet1_away.btagPNetCvL,
                # "Jet0_btagPNetQvG": jet1_away.btagPNetQvG,
                "Jet1_pt": jet2_away.pt,
                "Jet1_eta": jet2_away.eta,
                "Jet1_phi": jet2_away.phi,
                "Jet1_mass": jet2_away.mass,
                # "Jet1_btagPNetB": jet2_away.btagPNetB,
                # "Jet1_btagPNetCvB": jet2_away.btagPNetCvB,
                # "Jet1_btagPNetCvL": jet2_away.btagPNetCvL,
                # "Jet1_btagPNetQvG": jet2_away.btagPNetQvG,
                "Jet2_pt": jet3_away.pt,
                "Jet2_eta": jet3_away.eta,
                "Jet2_phi": jet3_away.phi,
                "Jet2_mass": jet3_away.mass,
                # "Jet2_btagPNetB": jet3_away.btagPNetB,
                # "Jet2_btagPNetCvB": jet3_away.btagPNetCvB,
                # "Jet2_btagPNetCvL": jet3_away.btagPNetCvL,
                # "Jet2_btagPNetQvG": jet3_away.btagPNetQvG,
                # "Jet3_pt": jet4_away.pt,
                # "Jet3_eta": jet4_away.eta,
                # "Jet3_phi": jet4_away.phi,
                # "Jet3_mass": jet4_away.mass,
                # "Jet3_btagPNetB": jet4_away.btagPNetB,
                # "Jet4_btagPNetCvB": jet4_away.btagPNetCvB,
                # "Jet4_btagPNetCvL": jet4_away.btagPNetCvL,
                # "Jet4_btagPNetQvG": jet4_away.btagPNetQvG,
                # AK4 Jet away but closest to FatJet0
                "JetClosestFatJet0_pt": ak4_closest_ak8.pt,
                "JetClosestFatJet0_eta": ak4_closest_ak8.eta,
                "JetClosestFatJet0_phi": ak4_closest_ak8.phi,
                "JetClosestFatJet0_mass": ak4_closest_ak8.mass,
                "JetClosestFatJet0_dR": ak4_closest_ak8.delta_r(candidatejet),
                "JetClosestFatJet0_dijetMass": (ak4_closest_ak8 + candidatejet).mass,
            }

        def skim(region, output_array):
            selections = regions[region]
            cut = selection.all(*selections)

            # to debug...
            # print(output_array.compute())
            # print(output_array[cut].compute())

            if "root:" in self._skim_outpath:
                skim_path = f"{self._skim_outpath}/{shift_name.replace('_', '')}/{self._year}/{dataset}/{region}"
            else:
                skim_path = (
                    Path(self._skim_outpath)
                    / shift_name.replace("_", "")
                    / self._year
                    / dataset
                    / region
                )
                skim_path.mkdir(parents=True, exist_ok=True)
            print("Saving skim to: ", skim_path)

            # possible TODO: add systematic weights?
            output["skim"][region] = dak.to_parquet(
                output_array[cut],
                str(skim_path),
                compute=False,
            )

            if shift_name == "nominal":

                # Fill cutflow hist
                allcuts = set()
                cut = selection.all(*allcuts)
                output["cutflow"].fill(
                    dataset=dataset,
                    region=region,
                    genflavor=self.normalize(genflavor, None),
                    cut=0,
                    weight=nominal_weight,
                )
                for i, cut in enumerate(selections):
                    allcuts.add(cut)
                    cumulative_cut = selection.all(*allcuts)
                    output["cutflow"].fill(
                        dataset=dataset,
                        region=region,
                        genflavor=self.normalize(genflavor, cumulative_cut),
                        cut=i + 1,
                        weight=nominal_weight[cumulative_cut],
                    )

                # Fill btag SF hist
                cut = selection.all(*selections)
                output["btagWeight"].fill(val=self.normalize(btag_SF, cut))

        if self._save_skim:
            if shift_name == "nominal":
                for region in regions:
                    if region == "signal-all":
                        skim(region, ak.zip({**output_array, **output_array_extra}, depth_limit=1))
                    else:
                        if isRealData:
                            if region == "control-zmumu":
                                skim(region, ak.zip({**output_array, **output_array_zmm}, depth_limit=1))
                            else:
                                skim(region, ak.zip(output_array, depth_limit=1))
                        else:
                            if "signal" in region:
                                skim(
                                    region, ak.zip({**output_array, **weights_dict}, depth_limit=1)
                                )
                            elif region == "ttbar" or region == "ttbar-extra":
                                output_array["weight"] = (
                                    ak.ones_like(events.run)
                                    if isRealData
                                    else weights_dict_mu["weight"]
                                )
                                skim(
                                    region,
                                    ak.zip({**output_array, **weights_dict_mu}, depth_limit=1),
                                )
                            elif region == "control-tt":
                                output_array["weight"] = (
                                    ak.ones_like(events.run)
                                    if isRealData
                                    else weights_dict_mu["weight"]
                                )
                                skim(
                                    region,
                                    ak.zip({**output_array, **weights_dict_mu}, depth_limit=1),
                                )
                            elif region == "control-zgamma":
                                output_array["weight"] = (
                                    ak.ones_like(events.run)
                                    if isRealData
                                    else weights_dict_gamma["weight"]
                                )
                                skim(
                                    region,
                                    ak.zip({**output_array, **weights_dict_gamma}, depth_limit=1),
                                )
                            elif region == "control-zmumu":
                                output_array["weight"] = (
                                    ak.ones_like(events.run)
                                    if isRealData
                                    else weights_dict_zmm["weight"]
                                )
                                skim(
                                    region,
                                    ak.zip({**output_array, **output_array_zmm, **weights_dict_zmm}, depth_limit=1),
                                )

            else:  # energy variation shift case
                for region in regions:
                    if region != "signal-all":
                        if isRealData:
                            skim(region, ak.zip(energy_var_array, depth_limit=1))
                        else:
                            if "signal" in region:
                                skim(
                                    region,
                                    ak.zip({**energy_var_array, **weights_dict}, depth_limit=1),
                                )
                            elif region == "ttbar" or region == "ttbar-extra":
                                output_array["weight"] = (
                                    ak.ones_like(events.run)
                                    if isRealData
                                    else weights_dict_mu["weight"]
                                )
                                skim(
                                    region,
                                    ak.zip({**energy_var_array, **weights_dict_mu}, depth_limit=1),
                                )
                            elif region == "control-tt":
                                output_array["weight"] = (
                                    ak.ones_like(events.run)
                                    if isRealData
                                    else weights_dict_mu["weight"]
                                )
                                skim(
                                    region,
                                    ak.zip({**energy_var_array, **weights_dict_mu}, depth_limit=1),
                                )
                            elif region == "control-zgamma":
                                output_array["weight"] = (
                                    ak.ones_like(events.run)
                                    if isRealData
                                    else weights_dict_gamma["weight"]
                                )
                                # only what the Z+gamma fit reads on top of energy_var_array:
                                # photon pT/phi, jet phi and MET for the selection, the two photon
                                # triggers, and the LHE photon pT for the V+gamma stitching
                                zgamma_shift_vars = {
                                    k: output_array[k]
                                    for k in (
                                        "Photon0_pt",
                                        "Photon0_phi",
                                        "FatJet0_phi",
                                        "MET",
                                        "Photon200",
                                        "Photon110EB_TightID_TightIso",
                                    )
                                    if k in output_array
                                }
                                if "LHEGammaPt" in gen_variables:
                                    zgamma_shift_vars["LHEGammaPt"] = gen_variables["LHEGammaPt"]
                                skim(
                                    region,
                                    ak.zip(
                                        {**energy_var_array, **zgamma_shift_vars, **weights_dict_gamma},
                                        depth_limit=1,
                                    ),
                                )
                            elif region == "control-zmumu":
                                output_array["weight"] = (
                                    ak.ones_like(events.run)
                                    if isRealData
                                    else weights_dict_zmm["weight"]
                                )
                                skim(
                                    region,
                                    ak.zip(
                                        {**energy_var_array, **output_array_zmm, **weights_dict_zmm}, depth_limit=1
                                    ),
                                )

        toc = time.time()
        output["filltime"] = toc - tic
        print(f"Time to fill histograms: {toc - tic:.2f} seconds")
        if shift_name is None:
            output["weightStats"] = weights.weightStatistics
        return output

    def postprocess(self, accumulator):
        pass
