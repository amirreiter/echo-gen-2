use crate::uspace::SurfaceMaterial;

pub trait SimulationFrequency {
    /// Get the frequency in hertz.
    fn hz() -> f32;

    /// The air absorption per meter.
    fn air_absorption() -> f32;

    /// Get a material's absorption coefficent for a frequency
    fn get_material_ac(mat: &SurfaceMaterial) -> f32;
}

#[allow(non_camel_case_types)]
pub struct F_125_HZ(());

#[allow(non_camel_case_types)]
pub struct F_250_HZ(());

#[allow(non_camel_case_types)]
pub struct F_500_HZ(());

#[allow(non_camel_case_types)]
pub struct F_1000_HZ(());

#[allow(non_camel_case_types)]
pub struct F_2000_HZ(());

#[allow(non_camel_case_types)]
pub struct F_4000_HZ(());

#[allow(non_camel_case_types)]
pub struct F_8000_HZ(());

#[allow(non_camel_case_types)]
pub struct F_16000_HZ(());

impl SimulationFrequency for F_125_HZ {
    fn hz() -> f32 {
        125.0
    }

    fn air_absorption() -> f32 {
        0.999305
    }

    fn get_material_ac(mat: &SurfaceMaterial) -> f32 {
        mat.ac_125hz
    }
}

impl SimulationFrequency for F_250_HZ {
    fn hz() -> f32 {
        250.0
    }

    fn air_absorption() -> f32 {
        0.997472
    }

    fn get_material_ac(mat: &SurfaceMaterial) -> f32 {
        mat.ac_250hz
    }
}

impl SimulationFrequency for F_500_HZ {
    fn hz() -> f32 {
        500.0
    }

    fn air_absorption() -> f32 {
        0.996090
    }

    fn get_material_ac(mat: &SurfaceMaterial) -> f32 {
        mat.ac_500hz
    }
}

impl SimulationFrequency for F_1000_HZ {
    fn hz() -> f32 {
        1000.0
    }

    fn air_absorption() -> f32 {
        0.990842
    }

    fn get_material_ac(mat: &SurfaceMaterial) -> f32 {
        mat.ac_1000hz
    }
}

impl SimulationFrequency for F_2000_HZ {
    fn hz() -> f32 {
        2000.0
    }

    fn air_absorption() -> f32 {
        0.970007
    }

    fn get_material_ac(mat: &SurfaceMaterial) -> f32 {
        mat.ac_2000hz
    }
}

impl SimulationFrequency for F_4000_HZ {
    fn hz() -> f32 {
        4000.0
    }

    fn air_absorption() -> f32 {
        0.894984
    }

    fn get_material_ac(mat: &SurfaceMaterial) -> f32 {
        mat.ac_4000hz
    }
}

impl SimulationFrequency for F_8000_HZ {
    fn hz() -> f32 {
        8000.0
    }

    fn air_absorption() -> f32 {
        0.710671
    }

    fn get_material_ac(mat: &SurfaceMaterial) -> f32 {
        1.0 - (1.0 - mat.ac_4000hz) * 0.5
    }
}

impl SimulationFrequency for F_16000_HZ {
    fn hz() -> f32 {
        16000.0
    }

    fn air_absorption() -> f32 {
        0.341084
    }

    fn get_material_ac(mat: &SurfaceMaterial) -> f32 {
        1.0 - (1.0 - mat.ac_4000hz) * 0.1
    }
}
