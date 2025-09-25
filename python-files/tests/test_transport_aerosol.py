# test_perform_transport.py

import unittest
import numpy as np

# Adjust import if the function resides in a different module
from util import perform_transport
from transport import transport_aerosol


def psat(T):
    """
    Saturation pressure of water (Pa) as function of temperature T (K).
    """
    return np.exp(34.494 - (4924.99 / ((T - 273) + 237.1))) / (((T - 273) + 105) ** 1.57)


class TestPerformTransport(unittest.TestCase):
    def setUp(self):
        # gas constant J / K * mol
        gas_constant = 8.314
        # Realistic parameters as provided
        self.L = 0.01
        self.nz = 10
        self.dz = self.L / self.nz
        # Cz runs from 0 to L inclusive in steps of dz
        self.Cz = np.arange(0, self.L + self.dz, self.dz)
        self.n = self.Cz.shape[0]

        # Initial concentration of water vapor (mol/m³) in each cell
        self.concentration_water = np.ones(self.n)
        # Initial oxygen concentration (mol/m³) in each cell
        self.concentration_oxygen = np.ones(self.n) * 2.0
        # Time step (s)
        self.time_step = 0.005
        # Air velocity array; given uin = 10 m/s, but u_a is zero → no advection
        self.velocity_air = np.zeros(self.n)
        # Water diffusion coefficient array; set to zero → no diffusion
        self.diffusion_coef_water = np.zeros(self.n)
        # Oxygen diffusion coefficient (scalar); zero → no diffusion
        self.diffusion_coef_oxygen = np.zeros(self.n)
        self.channel_width = 0.001
        self.channel_height = 0.001
        # Current density (A/m²)
        self.current_density = 1e4
        # Temperature (K) in each cell: 70°C + 273 = 343 K
        self.temperature =  np.ones(self.n) * (70 + 273)
        
        # Inlet temperature (K)
        self.Tin = 70 + 273
        # Inlet water vapor pressure (Pa) at Tin
        Pvin = psat(self.Tin)
        # Oxygen inlet concentration (mol/m³) from ideal gas: xo2*(Pin - Pvin)/(R*T)
        Pin = 120000.0
        xo2 = 0.21
        self.concentration_water_inlet = Pvin / (gas_constant * self.Tin)
        self.oxygen_inlet = (xo2 * (Pin - Pvin)) / (gas_constant * self.Tin)
        self.pressure_saturated_vapor = psat(self.temperature)


    def test_nominal_case_outputs_shapes_and_values(self):
        """
        Verify that perform_transport returns:
        - RH array of correct shape
        - V_air and concentration_water arrays of correct shape
        For nominal parameters with no advection/diffusion, check first-element RH boundary.
        """
        conc = self.concentration_water.copy()
        co2 = self.concentration_oxygen.copy()
        T = self.temperature.copy()

        RH, concentration_oxygen_updated, concentration_water_updated = transport_aerosol(
                        concentration_water = conc,
                        concentration_oxygen = co2,
                        time_step = self.time_step,
                        velocity_air = self.velocity_air,
                        diffusion_coef_water = self.diffusion_coef_water,
                        dz = self.dz,
                        diffusion_coef_oxygen = self.diffusion_coef_oxygen,
                        channel_width = self.channel_width,
                        channel_height = self.channel_height,
                        current_density = self.current_density,
                        concentration_water_inlet = self.concentration_water_inlet,
                        oxygen_inlet = self.oxygen_inlet,
                        number_cells=self.n - 1, # TODO Change variable name to number_cell_interfaces?
                        temperature = T,
                        pressure_saturated_vapor=self.pressure_saturated_vapor)
    
        # Check shapes
        self.assertEqual(RH.shape, (self.n,),
                         f"Expected RH shape {(self.n,)}, got {RH.shape}")
        self.assertEqual(concentration_oxygen_updated.shape, (self.n,),
                         f"Expected concentration_oxygen_updated shape {(self.n,)}, got {concentration_oxygen_updated.shape}")
        self.assertEqual(concentration_water_updated.shape, (self.n,),
                         f"Expected concentration_water_updated  shape {(self.n,)}, got {concentration_water_updated.shape}")

        # Since dt>0, but u_a and Dh2o, Do2 are zero, interior concentrations remain constant except boundaries:
        # concentration_water[0] == conc_waterin
        # RH[0] = (conc_waterin * R * T[0]) / Ps[0]
        expected_RH0 = (self.concentration_water_inlet * 8.314 * self.Tin) / self.pressure_saturated_vapor[0]
        self.assertTrue(np.isclose(RH[0], expected_RH0, rtol=1e-6),
                        f"RH[0] expected {expected_RH0}, got {RH[0]}")

    # @unittest.skip("not changed")
    def test_boundary_conditions_updated_correctly(self):
        """
        Check that boundaries are updated:
        - T[0] -> Tin, T[-1] -> T[-2]
        - concentration_water[0] -> conc_waterin, concentration_water[-1] -> old[-2]
        - Co2[0] -> Oin, Co2[-1] -> old[-2]
        """
        conc = np.linspace(1.0, 2.0, self.n)
        co2 = np.linspace(2.0, 4.0, self.n)
        T = np.linspace(300.0, 310.0, self.n)

        conc_old = conc.copy()
        co2_old = co2.copy()
        T_old = T.copy()

        RH, concentration_oxygen_updated, concentration_water_updated = transport_aerosol(
                        concentration_water = conc,
                        concentration_oxygen = co2,
                        time_step = self.time_step,
                        velocity_air = self.velocity_air,
                        diffusion_coef_water = self.diffusion_coef_water,
                        dz = self.dz,
                        diffusion_coef_oxygen = self.diffusion_coef_oxygen,
                        channel_width = self.channel_width,
                        channel_height = self.channel_height,
                        current_density = self.current_density,
                        concentration_water_inlet = self.concentration_water_inlet,
                        oxygen_inlet = self.oxygen_inlet,
                        number_cells=self.n - 1, # TODO Change variable name to number_cell_interfaces?
                        temperature = T,
                        pressure_saturated_vapor=self.pressure_saturated_vapor)
        

        # Temperature boundaries
        self.assertEqual(T[0], self.Tin,
                         "T[0] was not set to Tin")
        self.assertEqual(T[-1], T_old[-2],
                         "T[-1] was not set to T[-2]")

        # concentration_water boundaries
        self.assertEqual(concentration_water_updated[0], self.concentration_water_inlet,
                         "concentration_water[0] was not set to conc_waterin")
        self.assertEqual(concentration_water_updated[-1], conc_old[-2],
                         "concentration_water[-1] was not set to old[-2]")

        # Oxygen boundaries
        self.assertEqual(co2[0], self.oxygen_inlet,
                         "Co2[0] was not set to oxygen_inlet")
        self.assertEqual(co2[-1], co2_old[-2],
                         "Co2[-1] was not set to old[-2]")

    @unittest.skip("not changed")
    def test_invalid_shape_raises_index_error(self):
        """
        If an input array is shorter than Cz, interior indexing fails → IndexError.
        """
        conc = np.ones(3)    # too short (Cz length is 11)
        co2 = self.Co2.copy()
        V_air = self.V_air.copy()
        T = self.T.copy()

        with self.assertRaises(IndexError):
            perform_transport(
                concentration_water=conc,
                Co2=co2,
                V_air=V_air,
                dt=self.dt,
                u_a=self.u_a,
                Dh2o=self.Dh2o,
                dz=self.dz,
                Do2=self.Do2,
                W=self.W,
                H=self.H,
                current_density=self.current_density,
                T=T,
                Tin=self.Tin,
                concentration_waterin=self.conc_waterin,
                Oin=self.Oin,
                Ps=self.Ps,
                Cz=self.Cz,
                V_air_in=self.V_air_in,
                P=self.P,
            )
    @unittest.skip("not changed")
    def test_negative_dt_returns_finite_arrays(self):
        """
        Even if dt is negative, the function should return finite arrays of correct shape.
        """
        conc = self.conc_water.copy()
        co2 = self.Co2.copy()
        V_air = self.V_air.copy()
        T = self.T.copy()

        RH, V_air_out, conc_out = perform_transport(
            concentration_water=conc,
            Co2=co2,
            V_air=V_air,
            dt=-0.01,
            u_a=self.u_a,
            Dh2o=self.Dh2o,
            dz=self.dz,
            Do2=self.Do2,
            W=self.W,
            H=self.H,
            current_density=self.current_density,
            T=T,
            Tin=self.Tin,
            concentration_waterin=self.conc_waterin,
            Oin=self.Oin,
            Ps=self.Ps,
            Cz=self.Cz,
            V_air_in=self.V_air_in,
            P=self.P,
        )

        self.assertEqual(RH.shape, (self.n,),
                         f"Expected RH shape {(self.n,)}, got {RH.shape}")
        self.assertTrue(np.all(np.isfinite(RH)),
                        "Expected RH to have finite values even if dt is negative")

    @unittest.skip("not changed")
    def test_zero_pressure_produces_nan_or_inf(self):
        """
        Setting pressure[0] = 0 causes division by zero in volume balance → expect NaN or Inf.
        """
        conc = self.conc_water.copy()
        co2 = self.Co2.copy()
        V_air = self.V_air.copy()
        T = self.T.copy()
        P_zero = self.P.copy()
        P_zero[0] = 0.0  # force division by zero
        P_zero = np.ones_like(P_zero) * 0.0

        with np.errstate(divide='ignore', invalid='ignore'):
            RH, V_air_out, conc_out = perform_transport(
                concentration_water=conc,
                Co2=co2,
                V_air=V_air,
                dt=self.dt,
                u_a=self.u_a,
                Dh2o=self.Dh2o,
                dz=self.dz,
                Do2=self.Do2,
                W=self.W,
                H=self.H,
                current_density=self.current_density,
                T=T,
                Tin=self.Tin,
                concentration_waterin=self.conc_waterin,
                Oin=self.Oin,
                Ps=self.Ps,
                Cz=self.Cz,
                V_air_in=self.V_air_in,
                P=P_zero,
            )

        self.assertEqual(V_air_out.shape, (self.n,))
        self.assertTrue(np.any(np.isnan(V_air_out)) or np.any(np.isinf(V_air_out)),
                        "Expected NaN or Inf in RH when pressure contains zero")

    @unittest.skip("not changed")
    def test_invalid_types_raise_type_error(self):
        """
        Passing non-numeric types (e.g., string for dt or list for arrays) should raise an exception.
        """
        # dt as string
        with self.assertRaises(TypeError):
            perform_transport(
                concentration_water=self.conc_water,
                Co2=self.Co2,
                V_air=self.V_air,
                dt="invalid",
                u_a=self.u_a,
                Dh2o=self.Dh2o,
                dz=self.dz,
                Do2=self.Do2,
                W=self.W,
                H=self.H,
                current_density=self.current_density,
                T=self.T,
                Tin=self.Tin,
                concentration_waterin=self.conc_waterin,
                Oin=self.Oin,
                Ps=self.Ps,
                Cz=self.Cz,
                V_air_in=self.V_air_in,
                P=self.P,
            )

        # concentration_water as Python list (indexing with numpy arrays will fail)
        with self.assertRaises(Exception):
            perform_transport(
                concentration_water=[1, 1, 1, 1, 1],
                Co2=self.Co2,
                V_air=self.V_air,
                dt=self.dt,
                u_a=self.u_a,
                Dh2o=self.Dh2o,
                dz=self.dz,
                Do2=self.Do2,
                W=self.W,
                H=self.H,
                current_density=self.current_density,
                T=self.T,
                Tin=self.Tin,
                concentration_waterin=self.conc_waterin,
                Oin=self.Oin,
                Ps=self.Ps,
                Cz=self.Cz,
                V_air_in=self.V_air_in,
                P=self.P,
            )


if __name__ == "__main__":
    unittest.main()
