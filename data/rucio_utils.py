from __future__ import annotations

import getpass
import json
import os
import re
import subprocess
import time
from collections import defaultdict

from rucio.client import Client

os.environ["RUCIO_HOME"] = "/cvmfs/cms.cern.ch/rucio/x86_64/rhel9/py3/current"

"""
From https://github.com/PocketCoffea/PocketCoffea
"""


def get_proxy_path() -> str:
    """
    Checks if the VOMS proxy exists and if it is valid
    for at least 1 hour.
    If it exists, returns the path of it"""
    try:
        subprocess.run("voms-proxy-info -exists -hours 1", shell=True, check=True)
    except subprocess.CalledProcessError:
        raise Exception(
            "VOMS proxy expirend or non-existing: please run `voms-proxy-init -voms cms -rfc --valid 168:0`"
        )

    # Now get the path of the certificate
    proxy = subprocess.check_output("voms-proxy-info -path", shell=True, text=True).strip()
    return proxy


def get_rucio_client():
    try:
        nativeClient = Client(
            rucio_host="https://cms-rucio.cern.ch",
            auth_host="https://cms-rucio-auth.cern.ch",
            # account=getpass.getuser(),
            account=os.environ.get("RUCIO_ACCOUNT"),
            creds={"client_cert": get_proxy_path(), "client_key": get_proxy_path()},
            auth_type="x509",
        )
        return nativeClient

    except Exception as e:
        print("Wrong Rucio configuration, impossible to create client")
        raise e


def get_xrootd_sites_map():
    sites_xrootd_access = defaultdict(dict)
    if not os.path.exists(".sites_map.json"):
        print("Loading SITECONF info")
        sites = [
            (s, "/cvmfs/cms.cern.ch/SITECONF/" + s + "/storage.json")
            for s in os.listdir("/cvmfs/cms.cern.ch/SITECONF/")
            if s.startswith("T")
        ]
        for site_name, conf in sites:
            if not os.path.exists(conf):
                continue
            try:
                data = json.load(open(conf))
            except:
                continue
            for site in data:
                if site["type"] != "DISK":
                    continue
                # if site["rse"] == None:
                if site.get("rse") is None:
                    continue
                for proc in site["protocols"]:
                    if proc["protocol"] == "XRootD":
                        if proc["access"] not in ["global-ro", "global-rw"]:
                            continue
                        if "prefix" not in proc:
                            if "rules" in proc:
                                for rule in proc["rules"]:
                                    sites_xrootd_access[site["rse"]][rule["lfn"]] = rule["pfn"]
                        else:
                            sites_xrootd_access[site["rse"]] = proc["prefix"]
        json.dump(sites_xrootd_access, open(".sites_map.json", "w"))

    return json.load(open(".sites_map.json"))


def _get_pfn_for_site(path, rules):
    if isinstance(rules, dict):
        for rule, pfn in rules.items():
            if m := re.match(rule, path):
                grs = m.groups()
                for i in range(len(grs)):
                    pfn = pfn.replace(f"${i+1}", grs[i])
                return pfn
    else:
        return rules + "/" + path


def _list_replicas_with_retry(client, dids, max_retries=5, backoff=10):
    """
    Collect all replicas from Rucio, retrying on transient network errors
    (e.g. ChunkedEncodingError / ProtocolError: Response ended prematurely).
    """
    for attempt in range(1, max_retries + 1):
        try:
            return list(client.list_replicas(dids))
        except Exception as e:
            if attempt < max_retries:
                wait = backoff * attempt
                print(
                    f"  [Rucio] list_replicas failed (attempt {attempt}/{max_retries}): {e}"
                )
                print(f"  [Rucio] Retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"  [Rucio] list_replicas failed after {max_retries} attempts: {e}")
                raise


def get_dataset_files(
    dataset,
    whitelist_sites=None,
    blacklist_sites=None,
    regex_sites=None,
    output="first",
    request_replica=True,
):
    """
    This function queries the Rucio server to get information about the location
    of all the replicas of the files in a CMS dataset.

    The sites can be filtered in 3 different ways:
    - `whilist_sites`: list of sites to select from. If the file is not found there, raise an Exception.
    - `blacklist_sites`: list of sites to avoid. If the file has no left site, raise an Exception
    - `regex_sites`: regex expression to restrict the list of sites.

    The function can return all the possible sites for each file (`output="all"`)
    or the first site found for each file (`output="first"`, by default)
    """
    sites_xrootd_prefix = get_xrootd_sites_map()
    client = get_rucio_client()
    outsites = []
    outfiles = []
    replicas = _list_replicas_with_retry(client, [{"scope": "cms", "name": dataset}])
    for filedata in replicas:
        outfile = []
        outsite = []
        rses = filedata["rses"]
        found = False
        if whitelist_sites:
            for site in whitelist_sites:
                if site in rses:
                    # Check actual availability
                    meta = filedata["pfns"][rses[site][0]]
                    if (
                        meta["type"] != "DISK"
                        or meta["volatile"] == True
                        or filedata["states"][site] != "AVAILABLE"
                        or site not in sites_xrootd_prefix
                    ):
                        continue
                    outfile.append(_get_pfn_for_site(filedata["name"], sites_xrootd_prefix[site]))
                    outsite.append(site)
                    found = True

            if not found:
                print(
                    f"No SITE available in the whitelist for file {filedata['name']} - skipping dataset..."
                )
                if request_replica:
                    print("Will request replica")
                    # os.system(
                    #    f"rucio add-rule 'cms:{dataset}' 1 T1_US_FNAL_Disk --activity 'User AutoApprove' --lifetime 14000000 --ask-approval --comment ''"
                    try:
                        client.add_replication_rule(
                            dids=[{"scope": "cms", "name": dataset}],
                            copies=1,
                            rse_expression="T1_US_FNAL_Disk",
                            lifetime=14000000,
                            activity="User AutoApprove",
                            ask_approval=True,
                            comment="",
                        )
                        print("Replica requested successfully.")
                    except Exception as e:
                        if "DuplicateRule" in str(type(e)):
                            print(f"Rule already exists for {dataset}. Moving on.")
                        else:
                            # If it's a different error, we still want to know about it!
                            print(f"Failed to request replica for {dataset}: {e}")
                break
        else:
            possible_sites = list(rses.keys())
            if blacklist_sites:
                possible_sites = list(
                    filter(lambda key: key not in blacklist_sites, possible_sites)
                )

            if len(possible_sites) == 0:
                print(f"No SITE available for file {filedata['name']}")

            # now check for regex
            for site in possible_sites:
                if regex_sites:
                    if re.match(regex_sites, site):
                        # Check actual availability
                        meta = filedata["pfns"][rses[site][0]]
                        if (
                            meta["type"] != "DISK"
                            or meta["volatile"] == True
                            or filedata["states"][site] != "AVAILABLE"
                            or site not in sites_xrootd_prefix
                        ):
                            continue
                        outfile.append(
                            _get_pfn_for_site(filedata["name"], sites_xrootd_prefix[site])
                        )
                        outsite.append(site)
                        found = True
                else:
                    # Just take the first one
                    # Check actual availability
                    meta = filedata["pfns"][rses[site][0]]
                    if (
                        meta["type"] != "DISK"
                        or meta["volatile"] == True
                        or filedata["states"][site] != "AVAILABLE"
                        or site not in sites_xrootd_prefix
                    ):
                        continue
                    outfile.append(_get_pfn_for_site(filedata["name"], sites_xrootd_prefix[site]))
                    outsite.append(site)
                    found = True

        if not found:
            print(f"No SITE available for file {filedata['name']}")
        else:
            if output == "all":
                outfiles.append(outfile)
                outsites.append(outsite)
            elif output == "first":
                outfiles.append(outfile[0])
                outsites.append(outsite[0])

    return outfiles, outsites
