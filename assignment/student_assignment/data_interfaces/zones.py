"""Class to handle zone data for market_generator.

Created 7/25/20
@author Itai Ashlagi
Class creating zones
"""

import ast
import copy
import csv
import json
import os
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

from ..data_interfaces import Programs, Students
from ..definitions import CW2AA


def _column_values(frame: pd.DataFrame, column: str) -> np.ndarray:
    """A column's values as ``DataFrame.iterrows`` rows hand them out.

    Student tables always mix list and scalar columns, so their rows are
    object Series whose cells are the column's values boxed to Python
    objects -- exactly ``to_numpy(dtype=object)``.
    """
    return frame[column].to_numpy(dtype=object)


def _column_items(frame: pd.DataFrame, column: str):
    return zip(frame.index, _column_values(frame, column), strict=True)


class Zones:
    """Object to handle zone data for market_generator."""

    def __init__(
        self,
        config: dict,
        attendance_area_schools: pd.DataFrame,
        programs: Programs,
        students: Students,
        *,
        grade: str,
    ):
        """Create object to handle zone data.

        Args:
            config (Configerator.config): market generator configuration file
            attendance_area_schools (pd.DataFrame): schools indexed by
                attendance area.
            programs (Programs): program data interface.
            students (Students): student data interface.
            grade (str): the market's canonical grade.
        """
        self.grade = grade
        self.programs = programs
        self.aa_schools = attendance_area_schools
        self.aa_schools.index.name = "school_id"
        self.aa_schools = self.aa_schools.reset_index()
        self.students = students

        self.config = config
        self.zones_set = False
        self._zone_eligibility_matrix = None
        self._zone_priority_matrix = None

    def _get_area2school_id(self) -> tuple[dict, dict]:
        """Generate dictionaries mapping areas to schools and schools to areas.

        Returns:
            area2school_id (dict): dictionary from an area to a list of schools inside that area
            school_id2area (dict): dictionary from a school_id to the area it's inside
                (attendance area, block, block group, or tract)
        """
        if self.config["zone-building-blocks"] == "attendance_area":
            # TODO: figure out how to handle citywide schools in zones
            return (
                {
                    x: [x] for x in self.aa_schools["attendance_area"]
                },  # doesn't include citywide schools
                {
                    **{x: x for x in self.aa_schools["attendance_area"]},
                    **CW2AA,
                },  # adding citywide schools (is this needed? Possibly for zone files that include citywide schools)
            )
        elif self.config["zone-building-blocks"] in {
            "block_group",
            "block",
            "tract",
            "planning_area",
        }:
            building_block = {
                "block_group": "BlockGroup",
                "block": "Block",
                "tract": "Tract",
                "planning_area": "PlanningArea",
            }[self.config["zone-building-blocks"]]
            area2school_id = defaultdict(
                list,
                self.aa_schools.groupby(building_block)["school_id"]
                .apply(list)
                .to_dict(),
            )  # does not include citywide schools right now
            school_id2area = dict(
                zip(self.aa_schools.school_id, self.aa_schools[building_block])
            )
            return area2school_id, school_id2area
        elif self.config["zone-building-blocks"] == "home_based":
            return {}, {}
        else:
            raise ValueError(
                f"Unrecognized zone building block '{self.config['zone-building-blocks']}'. Please use 'attendance_area', "
                f"'block_group', 'block', 'tract', 'planning_area', or 'home_based'. "
            )

    def _create_zone(self, zone_file: str, concept: int = None) -> tuple[dict, list]:
        """Create list of areas in each zone and dictionary of area to zone id.

        Args:
            zone_file (str): path to zone csv file
            concept (int): 0 if concept 0 (which has a small error to correct, otherwise not used

        Returns:
            area_id2zone_id (dict): dictionary mapping an area_id to the zone_id that the area is a part of
            zone_lists (list): a list of sets containing the area_id's in each zone
        """
        if self.config["zone-building-blocks"] == "home_based" and concept is None:
            with open(zone_file) as f:
                student2programs = json.load(f)
            return student2programs, []

        zone_lists = []
        with open(zone_file, newline="", encoding="utf-8-sig") as zone_data:
            for line_number, row in enumerate(csv.reader(zone_data), start=1):
                areas = []
                for raw_area in row:
                    token = str(raw_area).strip()
                    if not token:
                        continue
                    try:
                        area = int(token)
                    except ValueError as exc:
                        raise ValueError(
                            f"Zone row {line_number} contains invalid area ID "
                            f"{raw_area!r}."
                        ) from exc
                    if area <= 0:
                        raise ValueError(
                            f"Zone row {line_number} contains non-positive area "
                            f"ID {area}."
                        )
                    areas.append(area + 1 if concept == 0 else area)

                if not areas:
                    raise ValueError(f"Zone row {line_number} is empty.")
                duplicates = [
                    area for area in dict.fromkeys(areas) if areas.count(area) > 1
                ]
                if duplicates:
                    raise ValueError(
                        f"Zone row {line_number} contains duplicate area IDs: "
                        f"{duplicates}."
                    )
                zone_lists.append(set(areas))

        if not zone_lists:
            raise ValueError("Zone file contains no zones.")
        area_id2zone_id = self._create_zone_dictionary(zone_lists)
        return area_id2zone_id, zone_lists

    def set_area_id2prog_list_dict(
        self,
        lp_zone_path_list: list[str] = None,
        lp_zone_dict_list: dict = None,
        remaining_programs_citywide: bool = False,
        lp_same_as_ge: bool = False,
    ):
        """Create a dictionary mapping an area to the list of accessible programs.

        Args:
            lp_zone_path_list (list): list of file paths for language or citywide program zones
            lp_zone_dict_list (dict): dictionary mapping areas to list of programs that should be made accessible
            remaining_programs_citywide (bool): whether or not to distribute all programs not mentioned in zones to all
                zones
            lp_same_as_ge (bool): whether language programs share the same zone
                layout as general-education programs.
        """
        if self.config["zone-building-blocks"] == "home_based":
            self.area_id2prog_list = self.area2zone
            self._update_programs_for_area()
            return

        self.get_area_id2ge_program_id_dict()
        self.citywide_program_ids = []
        lp_area_id2prog_list = {}
        if lp_zone_path_list is not None:
            for zone_path in lp_zone_path_list:
                with open(os.path.expanduser(zone_path)) as f:
                    s = f.read().rstrip("\n")
                try:
                    aaDict_new = ast.literal_eval(s)
                except (SyntaxError, ValueError) as exc:
                    raise ValueError(
                        f"Could not safely parse supplemental zone file {zone_path}."
                    ) from exc
                if not isinstance(aaDict_new, dict):
                    raise ValueError(
                        f"Supplemental zone file {zone_path} must contain a map."
                    )
                for k, v in aaDict_new.items():
                    lp_area_id2prog_list[k] = lp_area_id2prog_list.get(k, []) + v

        if lp_zone_dict_list is not None:
            for aaDict_new in lp_zone_dict_list:
                for k, v in aaDict_new.items():
                    lp_area_id2prog_list[k] = lp_area_id2prog_list.get(k, []) + v

        # Convert language program zones (attendance area) to match the zone
        # building blocks, by changing the keys of lp_area_id2prog_list to
        # corresponding block or block group.
        lp_area_id2prog_list = self.transform_aa_keys_to_building_blocks(
            lp_area_id2prog_list
        )

        if lp_same_as_ge:
            sch2pr_idx = self.programs.school_to_indices
            for area_id, prog_list in self.area_id2ge_program_id.items():
                program_idxs = [
                    y for x in prog_list for y in sch2pr_idx[int(x.split("-")[0])]
                ]
                lp_area_id2prog_list[area_id] = [
                    self.programs.codes[x] for x in program_idxs
                ]
            self.area_id2prog_list = lp_area_id2prog_list
        self.lp_area_id2prog_list = lp_area_id2prog_list

        # combine GE and LP zones
        area_id2prog_list = copy.deepcopy(self.area_id2ge_program_id)
        for area_id, program_list in self.lp_area_id2prog_list.items():
            area_id2prog_list[area_id] = (
                area_id2prog_list.get(area_id, []) + program_list
            )
        self.area_id2prog_list = area_id2prog_list

        if remaining_programs_citywide:
            self.add_remaining_schools_to_all_zones()

        # print("THIS IS STILL IN HERE MAKE SURE TO REFACATOR!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")

        # citywide_programs_df = pd.read_csv("../transformed_data.csv")
        # self.add_citywide_programs_to_zones(citywide_programs_df)

        self._update_programs_for_area()

    def transform_aa_keys_to_building_blocks(self, dict_to_update: int):
        """Convert the key in the input dictionary from attendance area to the type
        of zone-building-blocks. Supports blocks, block groups, and tracts.
        Inputs:
        - dict_to_update: the dictionary to update keys.
        """
        if self.config["zone-building-blocks"] == "attendance_area" or not len(
            dict_to_update
        ):
            return dict_to_update
        if self.config["zone-building-blocks"] not in [
            "block_group",
            "block",
            "tract",
            "planning_area",
        ]:
            warnings.warn(
                "Using AA keys for LP or citywide schools with "
                + self.config["zone-building-blocks"]
                + " zone-building-blocks might cause errors.",
                stacklevel=2,
            )
            return dict_to_update

        if list(dict_to_update.keys())[0] > 1000:
            # Attendance areas are 3 digit numbers. If the number > 1000, then
            # We assume that it is already the BG or Block.
            return dict_to_update

        # The dict to match the attendance area to block or block group.
        # The matching columns in aa_schools is "Block" and "Block Group", while
        # the zone-building-blocks is block or block_group, so we need to
        # reformat it to the respective column name.
        building_block = (
            self.config["zone-building-blocks"]
            .replace("_", " ")
            .title()
            .replace(" ", "")
        )
        if len(dict_to_update):
            warnings.warn(
                "Transforming AA keys for LP or citywide schools to keys in "
                + self.config["zone-building-blocks"]
                + " zone-building-blocks may be ambiguous because the mapping "
                "between attendance areas and blocks is not one-to-one.",
                stacklevel=2,
            )
        dict_to_match = {
            x: y
            for [x, y] in self.aa_schools[
                ["attendance_area", building_block]
            ].to_numpy()
        }
        dict_updated = {}
        for k, v in dict_to_update.items():
            k = dict_to_match[k]
            dict_updated[k] = dict_updated.get(k, []) + v
        # Remove duplicate values.
        for k, v in dict_updated.items():
            dict_updated[k] = list(set(v))

        return dict_updated

    def _update_programs_for_area(self):
        """Create a num_programs length indicator vector for each area indicating program eligibility."""
        area2progs_vec = {}
        for k, v in self.area_id2prog_list.items():
            prog_idxs = [x - 1 for x in self.programs.index_list(v)]
            vec = np.zeros(len(self.programs.program_df.index))
            vec[prog_idxs] = 1
            area2progs_vec[k] = np.array(vec, dtype=int)
        self.area2progs_vec = area2progs_vec
        # What a student in no zone holds: the programs every zone was given
        # because no zone owns them, which is empty unless ``restrict-zone``
        # spread them (see :meth:`add_remaining_schools_to_all_zones`).
        unzoned = np.zeros(len(self.programs.program_df.index), dtype=int)
        citywide = getattr(self, "citywide_program_ids", [])
        if citywide:
            unzoned[[x - 1 for x in self.programs.index_list(citywide)]] = 1
        self.unzoned_progs_vec = unzoned

    def programs_for_area_id(
        self,
        attendance_area: int,
        block_group: int,
        block: int,
        studentno: int,
        tract: int | None = None,
        planning_area: int | None = None,
    ):
        """Get a num_programs length indicator vector for an area indicating program eligibility.

        Note that for market_generator interface simplicity, we always pass attendance_area and block_group, then allow
        the zones object determine which is appropriate for the zones in use.

        Args:
            attendance_area (int): an attendance area school_id
            block_group (int): a census block group id
            block (int): a census block id
            studentno (int): the student number the eligibility is for
            tract (int): a census tract id, read under ``tract`` zones
            planning_area (int): a planning-area id, read under
                ``planning_area`` zones

        Returns:
            a binary np.ndarray with program eligibility for the area
        """
        # set up dictionary if you haven't before
        if not hasattr(self, "area2progs_vec"):
            self._update_programs_for_area()
        if self.config["zone-building-blocks"] == "attendance_area":
            # A student with no attendance area on file (or one no zone holds)
            # keeps the citywide programs every zone holds, rather than being
            # locked out of every program under ``restrict-zone``.
            return (
                self.area2progs_vec[attendance_area]
                if attendance_area in self.area2progs_vec
                else getattr(
                    self,
                    "unzoned_progs_vec",
                    np.zeros(len(self.programs.program_df.index), dtype=int),
                ).copy()
            )
        if self.config["zone-building-blocks"] == "home_based":
            return self.area2progs_vec[str(studentno)]

        area = {
            "block_group": block_group,
            "block": block,
            "tract": tract,
            "planning_area": planning_area,
        }[self.config["zone-building-blocks"]]
        try:
            return self.area2progs_vec[int(area)]
        except KeyError:
            return np.zeros(len(self.programs.program_df.index), dtype=int)
        except (TypeError, ValueError):
            # print(f"Missing {area_name} for student.")
            return np.zeros(len(self.programs.program_df.index), dtype=int)

    def get_area_id2ge_program_id_dict(self):
        """Create dictionary mapping zone_ids to list of area_id's and dictionary of area ids to eligible programs."""
        self.area2school_id, self.school_id2area = self._get_area2school_id()
        zone2area_list = defaultdict(
            list
        )  # dictionary mapping zone_id to list of area_ids in zone
        for area_id, zone_id in self.area2zone.items():
            zone2area_list[zone_id].append(area_id)

        area_id2program_id = {}
        for area_id, zone_id in self.area2zone.items():
            school_list_of_lists = []
            for area in list(zone2area_list[zone_id]):
                if area in self.area2school_id:
                    school_list_of_lists.append(self.area2school_id[area])
            school_list = [x for sublist in school_list_of_lists for x in sublist]
            area_id2program_id[area_id] = [
                f"{school_id}-GE-{self.grade}" for school_id in school_list
            ]

        self.zone2area_list = zone2area_list
        self.area_id2ge_program_id = area_id2program_id

    def add_remaining_schools_to_all_zones(self):
        """Add any program not in any zone (area_id2prog_list) to all zones."""
        programs_in_zones = {
            prog for prog_list in self.area_id2prog_list.values() for prog in prog_list
        }  # set of all programs
        remaining = set(self.programs.indices) - programs_in_zones
        attendance_schools = (
            set(self.aa_schools["school_id"])
            if "school_id" in self.aa_schools
            else set()
        )
        unowned = sorted(
            program
            for program in remaining
            if program.split("-")[1] == "GE"
            and program.split("-")[0].isdigit()
            and int(program.split("-")[0]) in attendance_schools
        )
        if unowned:
            warnings.warn(
                f"No zone owns attendance-school programs {unowned}; they are "
                "open to every zone, like a citywide program.",
                stacklevel=2,
            )
        self.citywide_program_ids = sorted(remaining)
        for program in list(remaining):
            for area_id in self.area_id2prog_list:
                self.area_id2prog_list[area_id].append(program)

    def add_citywide_programs_to_zones(self, citywide_programs: pd.DataFrame):
        """Add citywide programs from a provided DataFrame to all zones.

        Args:
            citywide_programs (pd.DataFrame): DataFrame with a column 'program_id' and 'Type'.
                                              Programs with 'Type' == 'Citywide' will be added
                                              to all zones.
        """
        # import pdb

        # pdb.set_trace()
        citywide_programs_df = citywide_programs.copy()
        # Filter the DataFrame to only include Citywide programs
        citywide_programs = citywide_programs_df[
            citywide_programs_df["Type"] == "Citywide"
        ]["program_id"].tolist()

        # Add each Citywide program to all zones
        for program in citywide_programs:
            for area_id in self.area_id2prog_list:
                if program not in self.area_id2prog_list[area_id]:
                    self.area_id2prog_list[area_id].append(program)

    def set_zone(self, zone_file: str | os.PathLike):
        """Set the current zones from a zone file.

        Args:
            zone_file: path to a zone CSV (or a home-based JSON) file
        """
        self.area2zone, self.zone2area_list = self._create_zone(
            os.path.expanduser(zone_file)
        )
        if self.config["zone-building-blocks"] == "attendance_area":
            self._add_unlisted_attendance_areas()
        if self.config["zone-building-blocks"] in [
            "attendance_area",
            "block_group",
            "block",
            "tract",
            "planning_area",
        ]:
            self.zones_set = True

    def _add_unlisted_attendance_areas(self):
        """Give each lived-in attendance area the zone file omits its own zone.

        An attendance-area zone file is a fixed list of school ids, while the
        students' areas come from the student table. When the district adds an
        area -- Mission Bay (1731) opened in 2026 after concept1zones.csv was
        written -- the first is stale as soon as the second is updated, and
        the new area's students would belong to no zone. An area with a school
        and at least one student is therefore its own zone. One without
        students stays unowned: its GE program is then spread to every zone
        under ``restrict-zone`` (see :meth:`add_remaining_schools_to_all_zones`).
        """
        if (
            getattr(self.students, "attendance_area", None) is None
            or "attendance_area" not in self.aa_schools
        ):
            return
        lived_in = {int(area) for area in self.students.attendance_area.unique()}
        with_school = set(self.aa_schools["attendance_area"].dropna().astype(int))
        unlisted = sorted((lived_in & with_school) - set(self.area2zone) - {0})
        for area in unlisted:
            self.area2zone[area] = len(self.zone2area_list)
            self.zone2area_list.append({area})
        if unlisted:
            warnings.warn(
                f"Attendance areas {unlisted} have students but are missing from "
                "the zone file; each was added as its own zone.",
                stacklevel=2,
            )

    # def set_zone_from_dict(self, zone_list: List, zone_dict: dict):
    #     """
    #     Set up zone object from already calculated zone list and zone dict.

    #     Args:
    #         zone_list (List): list of lists, inner lists containing areas for a single zone
    #         zone_dict (dict): dictionary mapping area_ids to zone_ids
    #     """
    #     self.zone2area_list = zone_list
    #     self.area2zone = zone_dict

    @staticmethod
    def _create_zone_dictionary(zone_list: list):
        """Create a dictionary mapping area_ids to zone_ids.

        Args:
            zone_list (List): list of lists, each inner list containing the areas in a zone

        Returns:
            dict mapping area_ids to zone_ids
        """
        if not zone_list:
            raise ValueError("A zone plan must contain at least one zone.")
        area2zone_id = {}
        for i, zone in enumerate(zone_list):
            areas = list(zone)
            if not areas:
                raise ValueError(f"Zone {i} is empty.")
            if len(areas) != len(set(areas)):
                raise ValueError(f"Zone {i} contains duplicate area IDs.")
            overlap = [area for area in areas if area in area2zone_id]
            if overlap:
                raise ValueError(
                    f"Area IDs are assigned to multiple zones: {overlap[:10]}"
                )
            area2zone_id.update({area: i for area in areas})
        return area2zone_id

    def get_studentno_to_zone_dict(self, student_data):
        if self.config["zone-building-blocks"] == "attendance_area":
            # SFUSD writes a missing attendance area as either blank or 0: the
            # SY25-26 and SY26-27 post-run extracts carry idSchoolAttendance
            # == 0 for 61 and 52 rows respectively, where SY24-25 and the
            # checked-in years use blanks only. 0 is not a school id anywhere
            # in the data, so treat it as the blank it stands for. Callers
            # already tolerate a student missing from this map -- see
            # GuardrailSetup, which falls back to a NaN zone.
            return {
                studentno: self.area2zone[area]
                for studentno, area in _column_items(student_data, "idschoolattendance")
                if pd.notna(area) and area != 0
            }
        elif self.config["zone-building-blocks"] == "block_group":
            return {
                studentno: self.area2zone[area]
                for studentno, area in _column_items(student_data, "census_blockgroup")
                if pd.notna(area)
            }
        elif self.config["zone-building-blocks"] == "block":
            return {
                studentno: self.area2zone[area]
                for studentno, area in _column_items(student_data, "census_block")
                if pd.notna(area)
            }
        elif self.config["zone-building-blocks"] == "tract":
            return {
                studentno: self.area2zone[area]
                for studentno, area in _column_items(student_data, "census_tract")
                if pd.notna(area)
            }
        elif self.config["zone-building-blocks"] == "planning_area":
            # A student outside every planning area belongs to no zone.
            return {
                studentno: self.area2zone[area]
                for studentno, area in _column_items(student_data, "planning_area")
                if pd.notna(area)
            }

    def get_program_idx_to_zone_dict(self) -> dict:
        """Create a dictionary mapping program indices to zone_ids.

        Returns:
            dict mapping program indices to zone_ids
        """
        prog2zone = {}
        for area, prog_list in self.area_id2prog_list.items():
            prog_idxs = [x - 1 for x in self.programs.index_list(prog_list)]
            prog2zone = {
                **prog2zone,
                **{idx: self.area2zone[area] for idx in prog_idxs},
            }
        return prog2zone

    @property
    def zone_priority_matrix(self) -> np.ndarray:
        """Create a 0-1 matrix indicating where students get in-zone priority.

        Note that this does not include sibling or CTIP zone exceptions.

        Returns:
            np.ndarray: 0-1 (num students) by (num programs) matrix where 1 indicates zone priority
        """
        if self._zone_priority_matrix is not None:
            return self._zone_priority_matrix

        self._zone_priority_matrix = np.zeros(
            (self.students.n, self.programs.num_programs), dtype=int
        )

        data = self.students.student_data
        # Column values exactly as ``row.<column>`` gave them, without a row
        # Series per student.
        # Only the zones' own unit beyond these three is read: a tract or a
        # planning area.
        extra = {"tract": "census_tract", "planning_area": "planning_area"}.get(
            self.config["zone-building-blocks"]
        )
        extras = (
            _column_values(data, extra)
            if extra is not None and extra in data.columns
            else [None] * len(data)
        )
        extra_name = self.config["zone-building-blocks"]
        for studentno, attendance_area, blockgroup, block, area in zip(
            data.index,
            _column_values(data, "idschoolattendance"),
            _column_values(data, "census_blockgroup"),
            _column_values(data, "census_block"),
            extras,
            strict=True,
        ):
            self._zone_priority_matrix[self.students.studentno2idx[studentno], :] = (
                self.programs_for_area_id(
                    attendance_area,
                    blockgroup,
                    block,
                    studentno,
                    **({extra_name: area} if area is not None else {}),
                )
            )
        return self._zone_priority_matrix

    @property
    def zone_eligibility_matrix(self) -> np.ndarray:
        """Create a 0-1 matrix indicating zone eligibility for each student-program pair.

        This differs from zone priority in terms of sibling, TK-promote and CTIP zone
        eligibility exeptions: ``sibling-access`` opens every program at a
        sibling's school, and ``tk-access`` (default false) the one program a
        TK-to-K promote is promoted into.

        Returns:
            np.ndarray: 0-1 (num students) by (num programs) matrix where 1 indicates zone eligibility
        """
        if self._zone_eligibility_matrix is not None:
            return self._zone_eligibility_matrix

        in_zone = self.zone_priority_matrix.copy()
        ctip = np.outer(
            self.students.student_data.ctip1.fillna(0).to_numpy(dtype=int),
            np.ones(self.programs.num_programs, dtype=int),
        )
        sibling_array = self.students.sibling(self.programs)
        in_zone += int(self.config["sibling-access"]) * sibling_array
        if self.config.get("tk-access", False):
            in_zone += self.students.promotion(self.programs.indices)
        in_zone += int(not self.config["restrict-zone"]) * 1
        in_zone += int(self.config["restrict-zone"] == "CTIP_access") * ctip
        in_zone = np.clip(in_zone, 0, 1)
        self._zone_eligibility_matrix = in_zone
        return self._zone_eligibility_matrix
