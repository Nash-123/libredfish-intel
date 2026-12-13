//! Intel S2600 BMC: standard Redfish; boot order by entry name (BIOS 02.01.0017+), no lockdown.
/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */

//! Intel S2600/redvirt Redfish emulator vendor implementation.
//!
//! Intel (Intel S2600-tools) is the OpenStack Redfish emulator backed by libvirt.
//! This vendor provides no-op overrides for BMC operations that Intel S2600 doesn't
//! support (BIOS configuration, password management, boot order, etc.),
//! allowing Carbide to manage Intel S2600-emulated machines for development and testing.
//!
//! Intel S2600 reports `"Vendor": "Intel S2600"` in the Redfish ServiceRoot.
//! The aliases "Contoso" and "Redvirt" are also accepted.

use crate::Assembly;
use reqwest::StatusCode;
use std::{collections::HashMap, path::Path, time::Duration};
use tokio::fs::File;
use tracing::info;

use crate::model::boot::Boot;
use crate::model::component_integrity::ComponentIntegrities;
use crate::model::sensor::GPUSensors;
use crate::model::service_root::RedfishVendor;
use crate::model::task::Task;
use crate::model::update_service::ComponentType;
use crate::{
    standard::RedfishStandard, BiosProfileType, MachineSetupStatus, Redfish, RedfishError,
};

pub struct Bmc {
    standard: RedfishStandard,
}

impl Bmc {
    pub fn new(standard: RedfishStandard) -> Result<Self, RedfishError> {
        Ok(Self { standard })
    }

    /// The system's `Boot.BootOrder`. Empty on BIOS older than 02.01.0017, which
    /// does not hand its boot list to the BMC.
    async fn boot_order(&self) -> Result<Vec<String>, RedfishError> {
        let order = self.standard.get_system().await?.boot.boot_order;
        if order.is_empty() {
            return Err(RedfishError::NotSupported(
                "BootOrder is empty: update the BIOS to 02.01.0017".to_string(),
            ));
        }
        Ok(order)
    }
}

/// The add-in card's UEFI HTTP boot entry, e.g. "UEFI HTTPv4: Network 00 at Riser 01 Slot 01".
/// Not its "UEFI IPv4:" (PXE) entry: NICo's DHCP only answers HTTPClient, so PXE gets no
/// boot file and the BIOS falls through to the disk. Intel-branded NICs read
/// "UEFI HTTPv4: Intel ..." and are skipped.
/// No riser entry (zero-DPU host): onboard port 1's HTTP boot entry,
/// "UEFI HTTPv4: Intel Network 00 at Baseboard".
/// ponytail: assumes Network 00 is the boot NIC, since names carry no MAC.
fn dpu_pxe_entry(order: &[String]) -> Option<&str> {
    let entries = || order.iter().map(String::as_str);
    entries()
        .find(|e| {
            e.starts_with("UEFI HTTPv4: ")
                && e.contains(" at Riser ")
                && !e.starts_with("UEFI HTTPv4: Intel ")
        })
        .or_else(|| {
            entries()
                .find(|e| e.starts_with("UEFI HTTPv4: ") && e.contains("Network 00 at Baseboard"))
        })
}

#[cfg(test)]
mod tests {
    use super::dpu_pxe_entry;

    #[test]
    fn falls_back_to_onboard_port_1_without_a_riser_entry() {
        let order: Vec<String> = [
            "Ubuntu",
            "UEFI IPv4: Intel Network 00 at Baseboard",
            "UEFI IPv4: Intel Network 01 at Baseboard",
            "UEFI HTTPv4: Intel Network 00 at Baseboard",
        ]
        .map(String::from)
        .to_vec();
        assert_eq!(
            dpu_pxe_entry(&order),
            Some("UEFI HTTPv4: Intel Network 00 at Baseboard")
        );
    }

    #[test]
    fn picks_the_riser_http_entry_not_pxe_onboard_or_intel_nics() {
        let order: Vec<String> = [
            "Ubuntu",
            "UEFI IPv4: Intel Network 00 at Baseboard",
            "UEFI HTTPv4: Intel X540 Network 00 at Riser 01 Slot 01",
            "UEFI IPv4: Network 00 at Riser 01 Slot 01",
            "UEFI HTTPv4: Network 00 at Riser 01 Slot 01",
        ]
        .map(String::from)
        .into();
        assert_eq!(
            dpu_pxe_entry(&order),
            Some("UEFI HTTPv4: Network 00 at Riser 01 Slot 01")
        );
        assert_eq!(dpu_pxe_entry(&order[..4]), None);
    }
}

impl Redfish for Bmc {
    fn std_redfish(&self) -> &RedfishStandard {
        &self.standard
    }

    fn get_gpu_sensors<'a>(
        &'a self,
    ) -> crate::RedfishFuture<'a, Result<Vec<GPUSensors>, RedfishError>> {
        Box::pin(async move { Err(RedfishError::NotSupported("no gpus".to_string())) })
    }

    fn machine_setup<'a>(
        &'a self,
        _boot_interface: Option<crate::BootInterfaceRef<'a>>,
        _bios_profiles: &'a HashMap<
            RedfishVendor,
            HashMap<String, HashMap<BiosProfileType, HashMap<String, serde_json::Value>>>,
        >,
        _selected_profile: BiosProfileType,
        _oem_manager_profiles: &'a HashMap<
            RedfishVendor,
            HashMap<String, HashMap<BiosProfileType, HashMap<String, serde_json::Value>>>,
        >,
    ) -> crate::RedfishFuture<'a, Result<Option<String>, RedfishError>> {
        Box::pin(async move {
            info!("Intel S2600: skipping machine_setup (emulator)");
            Ok(None)
        })
    }

    fn machine_setup_status<'a>(
        &'a self,
        _boot_interface: Option<crate::BootInterfaceRef<'a>>,
    ) -> crate::RedfishFuture<'a, Result<MachineSetupStatus, RedfishError>> {
        Box::pin(async move {
            Ok(MachineSetupStatus {
                is_done: true,
                diffs: vec![],
            })
        })
    }

    fn set_machine_password_policy<'a>(
        &'a self,
    ) -> crate::RedfishFuture<'a, Result<(), RedfishError>> {
        Box::pin(async move {
            info!("Intel S2600: skipping set_machine_password_policy (emulator)");
            Ok(())
        })
    }

    fn lockdown<'a>(
        &'a self,
        _target: crate::EnabledDisabled,
    ) -> crate::RedfishFuture<'a, Result<(), RedfishError>> {
        Box::pin(async move { Ok(()) })
    }

    fn lockdown_status<'a>(
        &'a self,
    ) -> crate::RedfishFuture<'a, Result<crate::Status, RedfishError>> {
        Box::pin(async move { Err(RedfishError::NotSupported("lockdown_status".to_string())) })
    }

    fn get_software_inventories<'a>(
        &'a self,
    ) -> crate::RedfishFuture<'a, Result<Vec<String>, RedfishError>> {
        Box::pin(async move {
            match self.standard.get_software_inventories().await {
                Ok(v) => Ok(v),
                // S2600BP BMCs have no UpdateService/FirmwareInventory. An empty
                // inventory lets NICo's site explorer finish instead of failing
                // the whole exploration.
                Err(RedfishError::HTTPErrorCode { status_code, .. })
                    if status_code == StatusCode::NOT_FOUND =>
                {
                    Ok(Vec::new())
                }
                Err(e) => Err(e),
            }
        })
    }

    fn update_firmware_multipart<'a>(
        &'a self,
        filename: &'a Path,
        _reboot: bool,
        timeout: Duration,
        _component_type: ComponentType,
    ) -> crate::RedfishFuture<'a, Result<String, RedfishError>> {
        Box::pin(async move {
            let firmware = File::open(&filename)
                .await
                .map_err(|e| RedfishError::FileError(format!("Could not open file: {}", e)))?;

            let update_service = self.standard.get_update_service().await?;

            if update_service.multipart_http_push_uri.is_empty() {
                return Err(RedfishError::NotSupported(
                    "Host BMC does not support HTTP multipart push".to_string(),
                ));
            }

            let parameters = "{}".to_string();

            let (_status_code, _loc, body) = self
                .standard
                .client
                .req_update_firmware_multipart(
                    filename,
                    firmware,
                    parameters,
                    &update_service.multipart_http_push_uri,
                    true,
                    timeout,
                )
                .await?;

            let task: Task =
                serde_json::from_str(&body).map_err(|e| RedfishError::JsonDeserializeError {
                    url: update_service.multipart_http_push_uri,
                    body,
                    source: e,
                })?;

            Ok(task.id)
        })
    }

    fn set_bios<'a>(
        &'a self,
        _values: HashMap<String, serde_json::Value>,
    ) -> crate::RedfishFuture<'a, Result<(), RedfishError>> {
        Box::pin(async move {
            info!("Intel S2600: skipping set_bios (emulator has no BIOS)");
            Ok(())
        })
    }

    fn reset_bios<'a>(&'a self) -> crate::RedfishFuture<'a, Result<(), RedfishError>> {
        Box::pin(async move {
            info!("Intel S2600: skipping reset_bios (emulator has no BIOS)");
            Ok(())
        })
    }

    fn change_uefi_password<'a>(
        &'a self,
        _current_uefi_password: &'a str,
        _new_uefi_password: &'a str,
    ) -> crate::RedfishFuture<'a, Result<Option<String>, RedfishError>> {
        Box::pin(async move {
            info!("Intel S2600: skipping change_uefi_password (emulator)");
            Ok(None)
        })
    }

    /// Puts the DPU's UEFI HTTP boot entry first in `Boot.BootOrder`. BIOS 02.01.0017 lists
    /// entries by display name (no BootOptions, no MACs), and the BIOS applies the
    /// change at the next POST, so the read-back only shows it after a reboot.
    fn set_boot_order_dpu_first<'a>(
        &'a self,
        _boot_interface: crate::BootInterfaceRef<'a>,
    ) -> crate::RedfishFuture<'a, Result<Option<String>, RedfishError>> {
        Box::pin(async move {
            let mut order = self.boot_order().await?;
            let Some(dpu) = dpu_pxe_entry(&order).map(str::to_owned) else {
                return Err(RedfishError::NotSupported(format!(
                    "no riser or onboard UEFI HTTPv4 entry in BootOrder {order:?}"
                )));
            };
            if order.first() == Some(&dpu) {
                return Ok(None);
            }
            order.retain(|e| *e != dpu);
            order.insert(0, dpu);
            let boot = Boot {
                boot_order: order,
                ..Default::default()
            };
            let url = format!("Systems/{}", self.standard.system_id());
            self.standard
                .client
                .patch(&url, HashMap::from([("Boot", boot)]))
                .await?;
            Ok(None)
        })
    }

    fn clear_uefi_password<'a>(
        &'a self,
        current_uefi_password: &'a str,
    ) -> crate::RedfishFuture<'a, Result<Option<String>, RedfishError>> {
        Box::pin(async move { self.change_uefi_password(current_uefi_password, "").await })
    }

    fn add_secure_boot_certificate<'a>(
        &'a self,
        _pem_cert: &'a str,
        _database_id: &'a str,
    ) -> crate::RedfishFuture<'a, Result<Task, RedfishError>> {
        Box::pin(async move {
            Err(RedfishError::NotSupported(
                "Intel S2600 emulator secure boot unsupported".to_string(),
            ))
        })
    }

    fn is_bios_setup<'a>(
        &'a self,
        _boot_interface: Option<crate::BootInterfaceRef<'a>>,
    ) -> crate::RedfishFuture<'a, Result<bool, RedfishError>> {
        Box::pin(async move { Ok(true) })
    }

    fn is_infinite_boot_enabled<'a>(
        &'a self,
    ) -> crate::RedfishFuture<'a, Result<Option<bool>, RedfishError>> {
        Box::pin(async move { Ok(Some(true)) })
    }

    fn enable_infinite_boot<'a>(&'a self) -> crate::RedfishFuture<'a, Result<(), RedfishError>> {
        Box::pin(async move {
            info!("Intel S2600: skipping enable_infinite_boot (emulator)");
            Ok(())
        })
    }

    fn trigger_evidence_collection<'a>(
        &'a self,
        _url: &'a str,
        _nonce: &'a str,
    ) -> crate::RedfishFuture<'a, Result<Task, RedfishError>> {
        Box::pin(async move { Err(RedfishError::NotSupported("not supported".to_string())) })
    }

    fn get_evidence<'a>(
        &'a self,
        _url: &'a str,
    ) -> crate::RedfishFuture<'a, Result<crate::model::component_integrity::Evidence, RedfishError>>
    {
        Box::pin(async move { Err(RedfishError::NotSupported("not supported".to_string())) })
    }

    fn get_firmware_for_component<'a>(
        &'a self,
        _component_integrity_id: &'a str,
    ) -> crate::RedfishFuture<
        'a,
        Result<crate::model::software_inventory::SoftwareInventory, RedfishError>,
    > {
        Box::pin(async move { Err(RedfishError::NotSupported("not supported".to_string())) })
    }

    fn get_component_ca_certificate<'a>(
        &'a self,
        _url: &'a str,
    ) -> crate::RedfishFuture<
        'a,
        Result<crate::model::component_integrity::CaCertificate, RedfishError>,
    > {
        Box::pin(async move { Err(RedfishError::NotSupported("not supported".to_string())) })
    }

    fn get_chassis_assembly<'a>(
        &'a self,
        _chassis_id: &'a str,
    ) -> crate::RedfishFuture<'a, Result<Assembly, RedfishError>> {
        Box::pin(async move { Err(RedfishError::NotSupported("not supported".to_string())) })
    }

    fn ac_powercycle_supported_by_power(&self) -> bool {
        false
    }

    fn is_boot_order_setup<'a>(
        &'a self,
        _boot_interface: crate::BootInterfaceRef<'a>,
    ) -> crate::RedfishFuture<'a, Result<bool, RedfishError>> {
        Box::pin(async move {
            let order = self.boot_order().await?;
            let first = order.first().map(String::as_str);
            Ok(dpu_pxe_entry(&order).is_some_and(|dpu| first == Some(dpu)))
        })
    }

    fn get_component_integrities<'a>(
        &'a self,
    ) -> crate::RedfishFuture<'a, Result<ComponentIntegrities, RedfishError>> {
        Box::pin(async move { Err(RedfishError::NotSupported("not supported".to_string())) })
    }
}
