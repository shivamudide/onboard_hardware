"""rpusim: an operator-level latency/energy simulator for robot policy inference.

Level-1.5 performance model (analytical roofline + calibrated software overheads)
for the repeated action-generation loop of modern robot foundation policies
(flow-matching / diffusion VLAs), evaluated on:

  * existing hardware  (Jetson AGX Orin, Jetson Thor, RTX 4090, L40, H100)
  * a proposed SRAM-resident robot co-processor (RPU-1)

Every hardware number and workload shape is sourced; see README.md for the
citation list. GPU software overheads are calibrated against published,
measured latencies (validate.py) rather than assumed.
"""

__version__ = "0.1.0"
