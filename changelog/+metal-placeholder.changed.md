<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->
Report why Metal is unavailable when explicitly selecting `metal` or `metal:0`.
Warp still runs on the CPU on macOS and does not expose a Metal device.
