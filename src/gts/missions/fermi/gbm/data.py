#! python
# Copyright 2017-2022 by Universities Space Research Association (USRA). All rights reserved.
#
# Developed by: William Cleveland and Adam Goldstein
#               Universities Space Research Association
#               Science and Technology Institute
#               https://sti.usra.edu
#
# Developed by: Daniel Kocevski and Joshua Wood
#               National Aeronautics and Space Administration (NASA)
#               Marshall Space Flight Center
#               Astrophysics Branch (ST-12)
#
# Developed by: Lorenzo Scotton
#               University of Alabama in Huntsville
#               Center for Space Plasma and Aeronomic Research
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing permissions and limitations under the
# License.
#
import os
import glob
import numpy as np

from pathlib import Path
from astropy import units as au

from gdt.missions.fermi.time import Time
from gdt.missions.fermi.gbm.trigdat import Trigdat
from gdt.missions.fermi.gbm.finders import ContinuousFinder, TriggerFinder


def trigger_wildcards(trigger_id, detectors):
    """Retrieve file wildcards for triggered data

    Args:
        trigger_id (str): GBM trigger ID string (burst number)
        detectors (List[str]): List of detector names to include

    Returns:
        (List[[str, List[str]]])
    """
    return [[trigger_id, [f"glg_trigdat_all_bn{trigger_id}_v??.fit"] + \
        [f"glg_tte_{det}_bn{trigger_id}_v??.fit" for det in detectors]]]

def continuous_wildcards(time_range, detectors, step = 1 * au.hour, next_hour_buffer=5 * au.minute):
    """Retrieve file wildcards for continuous data spanning a time range

    Args:
        time_range (List[astropy.time.Time]): List with the start and stop Time objects of a time range
        detectors (List[str]): List of detector names to include
        step (astropy.units.quantity.Quantity): File time step size. Default is 1 hour for GBM's hourly files
        next_hour_buffer (astropy.units.quantity.Quantity): Buffer period to the next hourly file.
            Default is 5 minutes to encompass the 2 minute overlap of GBM's hourly files.

    Returns:
        (List[[Time, List[str]]])
    """
    # ensure time range is increasing
    time_range = sorted(time_range)

    # match step size to time range when smaller
    if time_range[1] - time_range[0] < step:
        step = time_range[1] - time_range[0]

    # build list of times
    times = []
    value = time_range[0]
    while value <= time_range[1]:
        times.append(value)
        value += step

    # handle buffer to the next hour
    if times[-1].datetime.minute * au.minute >= 60 * au.minute - next_hour_buffer:
        times.append(times[-1] + next_hour_buffer + 1 * au.minute)

    # group wildcards by day since we use daily directories at HEASARC
    wildcards = []
    for time in times:
        if len(wildcards) == 0 or time.datetime.date() != wildcards[-1][0].datetime.date():
            wildcards.append([time, []])

        for wildcard in [time.datetime.strftime("glg_poshist_all_%y%m%d_v??.fit")] + \
            [time.datetime.strftime(f"glg_tte_{det}_%y%m%d_%Hz_v??.fit.gz") for det in detectors]:
            if wildcard not in wildcards[-1][1]:
                wildcards[-1][1].append(wildcard)

    return wildcards

def process_wildcards(finder_class, path, wildcards, **kwargs):
    """Method to find or download a set of file names using wildcards.
    Each wildcard is expected to provide a single file match, 
    e.g. glg_tte_n0_170817_12z_v??.fit instead of glg_tte_n0_170817_??z_v??.fit

    Args:
        finder_class (ContinuousFinder | TriggerFinder): A GBM data finder class
        path (str): Path where files are located
        wildcards (List): A list containing pairs of finder keys and file
            wildcard names that should be found at the given finder key.
            The keys should be Time objects for continuous data and trigger IDs
            for trigger data.
        **kwargs (optional): Optional keyword arguments for finder_class

    Returns:
        (List[Path])
    """
    files = []
    finder = None
    finder_key = None
    for key, names in wildcards:
        for name in names:
            file = glob.glob(os.path.join(path, name))
            if len(file):
                files.append(Path(file[-1]))
                continue

            filetype = name.split("_v")[0]
            extension = name.split(".")[-1]

            # construct finder once to avoid pinging HEASARC frequently
            if finder is None:
                finder = finder_class(key, **kwargs)
                finder_key = key
            elif key != finder_key:
                finder.cd(key)
                finder_key = key

            remote_files = finder._file_filter(finder.files, filetype, extension)
            file = finder.get(path, remote_files)
            if len(file):
                files.append(file[-1])
            else:
                raise ValueError(f"Missing file. {name} does not match local or remote files.")

    return files

def sort_tte(files):
    """Sort TTE files according to detector name

    Args:
        files (List[Path]): List of files to sort

    Returns:
        (tuple(dict, List[Path]): Dictionary of TTE files and list of spacecraft position files (GbmPosHist or Trigdat)
    """
    tte_files = {}
    pos_files = []
    for file in files:
        if "glg_tte_" in str(file):
            det = file.name.split("_")[2]
            if det in tte_files:
                tte_files[det].append(file)
            else:
                tte_files[det] = [file]
        else:
            pos_files.append(file)

    return tte_files, pos_files

def get_data(trigger, time_range, settings, data_directory, protocol='HTTPS'):
    """Method for downloading data needed by the targeted search for a trigger

    Args:
        trigger (str, :class:`Time`): GBM trigger ID string (burst number) for analyzing triggered data OR
                                      a Time() object for analyzing continuous data
        time_range (List[float]): Start and stop the requested data range in seconds relative to trigger
        settings (gts.core.configuration.InstrumentConfiguration): GBM instrument settings
        data_directory (str): Directory for downloaded data. Data will appear in a subfolder formatted as
                              'data/trigger_id' for triggered data and 'data/#########.###' for continuous data.
        protocol (str): Download protocol. Can be 'HTTPS' or 'FTP'. 'AWS' is unsupported.

    Returns:
        (Time, [str, str, ...], str): tuple with Time() formatted trigger time, 
                                      list of TTE file paths, and spacecraft position path
    """
    continuous = isinstance(trigger, Time)

    if continuous:
        path = f"{data_directory}/{trigger.fermi:.3f}"
        wildcards = continuous_wildcards(trigger + np.array(time_range) * au.second, settings['detectors'])
        finder_class = ContinuousFinder
    else:
        path = f"{data_directory}/{trigger}"
        wildcards = trigger_wildcards(trigger, settings['detectors'])
        finder_class = TriggerFinder

    files = process_wildcards(finder_class, path, wildcards)
    tte_files, pos_files = sort_tte(files)
    trigtime = trigger if continuous else \
        Time(Trigdat.open(pos_files[0]).headers[0]['TRIGTIME'], format='fermi')

    return trigtime, tte_files, pos_files
