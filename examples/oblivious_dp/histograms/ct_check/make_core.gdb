# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Runs ct_harness up to `ct_begin`, where checkct.ini starts the analysis.
# The caller writes the core dump; see README.md.

set pagination off
set confirm off
# Resolve all dynamic symbols at startup, so the core dump holds their code.
set env LD_BIND_NOW=1
# BINSEC does not decode AVX instructions; keep glibc from selecting them.
set env GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX_Usable,-AVX2_Usable,-AVX,-AVX2,-AVX512F
break ct_begin
run
