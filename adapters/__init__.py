"""Benchmark adapters for Strain Kallfu Zero Sprint 4 generalist agent."""

from adapters.base import BaseAdapter
from adapters.pi_bench import PiBenchAdapter
from adapters.car_bench import CARBenchAdapter
from adapters.bwim import BWIMAdapter
from adapters.fieldwork import FieldWorkArenaAdapter
from adapters.officeqa import OfficeQAAdapter

ADAPTERS: list[BaseAdapter] = [
    PiBenchAdapter(),
    CARBenchAdapter(),
    BWIMAdapter(),
    FieldWorkArenaAdapter(),
    OfficeQAAdapter(),
]
