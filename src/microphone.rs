use std::f32;

use obvhs::ray::Ray;

use crate::shared::{Vector3, db_to_amplitude};

/// Specified in **dB**, NOT amplitude.
pub struct FrequencyPolarProfile {
    pub deg0: f32,
    pub deg30: f32,
    pub deg60: f32,
    pub deg90: f32,
    pub deg120: f32,
    pub deg150: f32,
    pub deg180: f32,
}

impl FrequencyPolarProfile {
    #[inline(always)]
    pub fn get_response_at_angle(&self, angle_deg: f32) -> f32 {
        let angle = angle_deg.clamp(0.0, 180.0);

        if angle <= 0.0 {
            return self.deg0;
        } else if angle <= 30.0 {
            let t = angle / 30.0;
            return self.deg0 * (1.0 - t) + self.deg30 * t;
        } else if angle <= 60.0 {
            let t = (angle - 30.0) / 30.0;
            return self.deg30 * (1.0 - t) + self.deg60 * t;
        } else if angle <= 90.0 {
            let t = (angle - 60.0) / 30.0;
            return self.deg60 * (1.0 - t) + self.deg90 * t;
        } else if angle <= 120.0 {
            let t = (angle - 90.0) / 30.0;
            return self.deg90 * (1.0 - t) + self.deg120 * t;
        } else if angle <= 150.0 {
            let t = (angle - 120.0) / 30.0;
            return self.deg120 * (1.0 - t) + self.deg150 * t;
        } else {
            let t = (angle - 150.0) / 30.0;
            return self.deg150 * (1.0 - t) + self.deg180 * t;
        }
    }
}

pub struct PolarProfile {
    pub f1000: FrequencyPolarProfile,
    pub f2000: FrequencyPolarProfile,
    pub f4000: FrequencyPolarProfile,
    pub f8000: FrequencyPolarProfile,
    pub f16000: FrequencyPolarProfile,
}

impl PolarProfile {
    #[inline(always)]
    pub fn get_response_at_frequency_and_angle(&self, frequency_hz: f32, angle_deg: f32) -> f32 {
        if frequency_hz <= 1000.0 {
            return self.f1000.get_response_at_angle(angle_deg);
        } else if frequency_hz <= 2000.0 {
            let t = (frequency_hz - 1000.0) / 1000.0;
            let resp1 = self.f1000.get_response_at_angle(angle_deg);
            let resp2 = self.f2000.get_response_at_angle(angle_deg);
            return resp1 * (1.0 - t) + resp2 * t;
        } else if frequency_hz <= 4000.0 {
            let t = (frequency_hz - 2000.0) / 2000.0;
            let resp1 = self.f2000.get_response_at_angle(angle_deg);
            let resp2 = self.f4000.get_response_at_angle(angle_deg);
            return resp1 * (1.0 - t) + resp2 * t;
        } else if frequency_hz <= 8000.0 {
            let t = (frequency_hz - 4000.0) / 4000.0;
            let resp1 = self.f4000.get_response_at_angle(angle_deg);
            let resp2 = self.f8000.get_response_at_angle(angle_deg);
            return resp1 * (1.0 - t) + resp2 * t;
        } else if frequency_hz <= 16000.0 {
            let t = (frequency_hz - 8000.0) / 8000.0;
            let resp1 = self.f8000.get_response_at_angle(angle_deg);
            let resp2 = self.f16000.get_response_at_angle(angle_deg);
            return resp1 * (1.0 - t) + resp2 * t;
        } else {
            // Frequencies above 16kHz use the 16kHz response
            return self.f16000.get_response_at_angle(angle_deg);
        }
    }
}

pub struct MicrophoneProfile {
    pub polar_profile: PolarProfile,
}

pub struct Microphone {
    pub position: Vector3,
    pub direction: Vector3,
    pub profile: MicrophoneProfile,
}

impl Microphone {
    /// Returns relative amplitude despite profile being specified in dB.
    pub fn calculate_response(&self, ray: &Ray, frequency_hz: f32) -> f32 {
        let angle_degrees = self.direction.angle_between(-ray.direction).to_degrees();
        let db = self
            .profile
            .polar_profile
            .get_response_at_frequency_and_angle(frequency_hz, angle_degrees);

        db_to_amplitude(db)
    }
}

pub const MIC_PROFILE_4041_SP_OMNI: MicrophoneProfile = MicrophoneProfile {
    polar_profile: PolarProfile {
        f1000: FrequencyPolarProfile {
            deg0: 0.0,
            deg30: 0.0,
            deg60: 0.0,
            deg90: 0.0,
            deg120: 0.0,
            deg150: 0.0,
            deg180: 0.0,
        },
        f2000: FrequencyPolarProfile {
            deg0: 0.0,
            deg30: 0.0,
            deg60: 0.0,
            deg90: -1.0,
            deg120: -1.0,
            deg150: -1.5,
            deg180: -1.0,
        },
        f4000: FrequencyPolarProfile {
            deg0: 0.0,
            deg30: -1.0,
            deg60: -1.5,
            deg90: -2.5,
            deg120: -3.15,
            deg150: -4.5,
            deg180: -5.0,
        },
        f8000: FrequencyPolarProfile {
            deg0: 0.0,
            deg30: -1.0,
            deg60: -4.0,
            deg90: -8.0,
            deg120: -10.0,
            deg150: -10.0,
            deg180: -10.0,
        },
        f16000: FrequencyPolarProfile {
            deg0: 0.0,
            deg30: -4.0,
            deg60: -10.0,
            deg90: -20.0,
            deg120: -23.5,
            deg150: -25.0,
            deg180: -23.5,
        },
    },
};

pub const MIC_PROFILE_SM57: MicrophoneProfile = MicrophoneProfile {
    polar_profile: PolarProfile {
        f1000: FrequencyPolarProfile {
            deg0: 0.0,
            deg30: -0.15,
            deg60: -3.0,
            deg90: -5.0,
            deg120: -10.0,
            deg150: -17.0,
            deg180: -20.0,
        },
        f2000: FrequencyPolarProfile {
            deg0: 0.0,
            deg30: -0.5,
            deg60: -3.5,
            deg90: -5.0,
            deg120: -11.0,
            deg150: -18.0,
            deg180: -19.5,
        },
        f4000: FrequencyPolarProfile {
            deg0: 0.0,
            deg30: 0.0,
            deg60: -2.5,
            deg90: -10.0,
            deg120: -15.0,
            deg150: -15.5,
            deg180: -10.0,
        },
        f8000: FrequencyPolarProfile {
            deg0: 0.0,
            deg30: -0.8,
            deg60: -4.8,
            deg90: -10.0,
            deg120: -15.0,
            deg150: -15.0,
            deg180: -13.5,
        },
        f16000: FrequencyPolarProfile {
            deg0: 0.0,
            deg30: -1.0,
            deg60: -10.0,
            deg90: -12.0,
            deg120: -19.5,
            deg150: -25.0,
            deg180: -23.5,
        },
    },
};
