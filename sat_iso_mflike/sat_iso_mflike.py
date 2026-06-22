""".. module:: SATISOMFLike

:Synopsis: Definition of python-native CMB likelihood for SAT ISO data

:Author: SO Collaboration

"""

from mflike.mflike import _MFLike
import numpy as np


class SATISOMFLike(_MFLike):
    """
    Likelihood for SAT ISO data
    """

    file_base_name = "sat_iso"

    install_options = None

    # This is technically optional
    # I just wanted to get rid of the
    # logp_const term (which is the log determinant)
    # so that cobaya properly outputs chi-squared
    def logp(self, **params_values) -> float:
        cl = self.provider.get_Cl(ell_factor=True)
        fg_totals = self.provider.get_fg_totals()
        return self._loglike(cl, fg_totals, params_values) - self.logp_const

    # Same applies here, this is just
    # to modify the theory spectra so that they are
    # C_ells and not D_ells and to convert them in the appropriate units
    def get_modified_theory(self,
                            Dls: dict,
                            fg_totals: list,
                            **nuis_params) -> dict:
        r"""
        Takes the theory :math:`D_{\ell}`, sums it to the total
        foreground power spectrum (possibly computed with bandpass
        shift and bandpass integration) computed by ``_get_foreground_model``
        and applies calibration,
        polarization angles rotation and systematic templates.

        :param Dls: CMB theory spectra
        :param fg_totals: dictionary of foreground spectra
        :param nuis_params: dictionary of nuisance and foregrounds parameters

        :return: the CMB+foregrounds :math:`D_{\ell}` dictionary,
                 modulated by systematics
        """
        clK_2dl_muK = self.l_bpws * (self.l_bpws + 1) / (2 * np.pi) * 1e12
        clK_2dl_muK[0] = 1e12
        cmbfg_dict = {
            # Sum CMB and FGs
            (s, exp1, exp2): (Dls[s] + total_fg[i, j]) / clK_2dl_muK
            for i, exp1 in enumerate(self.experiments)
            for j, exp2 in enumerate(self.experiments)
            for s, total_fg in zip(self.requested_cls, fg_totals)
        }

        # Apply alm based calibration factors
        self._calibrate_spectra(cmbfg_dict, **nuis_params)

        # Introduce spectra rotations
        cmbfg_dict = self._get_rotated_spectra(cmbfg_dict, **nuis_params)

        # Introduce templates of systematics from file, if needed
        if self.systematics_template:
            cmbfg_dict = self._get_template_from_file(
                cmbfg_dict,
                **nuis_params
            )

        # Built theory
        dls_dict = {}
        for m in self.spec_meta:
            p = m["pol"]
            if p in ["tt", "ee", "bb"]:
                dls_dict[p, m["t1"], m["t2"]] = cmbfg_dict[p, m["t1"], m["t2"]]
            else:  # ['te','tb','eb']
                # case with symmetrize = False and ET/BT/BE spectra
                if m["hasYX_xsp"]:
                    dls_dict[
                        p,
                        m["t2"],
                        m["t1"]
                    ] = cmbfg_dict[p, m["t2"], m["t1"]]
                else:  # case of TE/TB/EB spectra, or symmetrize = True
                    dls_dict[
                        p,
                        m["t1"],
                        m["t2"]
                    ] = cmbfg_dict[p, m["t1"], m["t2"]]

                # if symmetrize = True, dls_dict has already been set
                # equal to cmbfg_dict[p, m["t1"], m["t2"]
                # now we add cmbfg_dict[p, m["t2"], m["t1"] and we average them
                # as we do for our data
                if self.defaults["symmetrize"]:
                    dls_dict[
                        p,
                        m["t1"],
                        m["t2"]
                    ] += cmbfg_dict[p, m["t2"], m["t1"]]
                    dls_dict[p, m["t1"], m["t2"]] *= 0.5

        return dls_dict
