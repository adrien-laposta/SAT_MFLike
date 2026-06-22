from cobaya.theory import Theory
import numpy as np


def _load_template(path):
    data = np.loadtxt(path)
    ell = data[:, 0].astype(int)
    # lmax = np.max(ell)

    cls = {"ell": ell}
    columns = {
        "tt": 1,
        "ee": 2,
        "bb": 3,
        "te": 4
    }
    for spec, cid in columns.items():
        cls[spec] = data[:, cid]
        if spec == "te":
            cls["et"] = data[:, cid]
    return cls


class CMBTemplate(Theory):
    scalar_tensor_cls_template: str
    scalar_cls_template: str

    def initialize(self):
        self.scalar_tensor_cls = _load_template(
            self.scalar_tensor_cls_template
        )
        self.scalar_cls = _load_template(
            self.scalar_cls_template
        )

    def get_can_provide(self):
        return ["Cl"]

    def get_can_support_params(self):
        return ["r", "Alens"]

    def must_provide(self, **requirements):
        """
        Here should create a requested spectra/lmax
        from the likelihood requirements so that we can only
        loop over requested cls and cut them appropriately
        """
    def calculate(self, state, want_derived, **params_values_dict):
        cls = {"ell": self.scalar_cls["ell"]}
        for spectrum in ["tt", "ee", "bb", "te", "et"]:
            cl_s = self.scalar_cls[spectrum]
            cl_t = self.scalar_tensor_cls[spectrum] - cl_s
            cls[spectrum] = (
                params_values_dict.get("Alens", 1.0) * cl_s
                + params_values_dict.get("r", 0.0) * cl_t
            )
        # Add a cutting scale with required lmax
        state["Cl"] = {
            spectrum: value for spectrum, value in cls.items()
        }

    def get_Cl(self, ell_factor=True):
        if ell_factor:
            return self.current_state["Cl"]
        else:
            ell = self.current_state["Cl"]["ell"]
            cl2dl = ell * (ell + 1) / (2 * np.pi)
            return {
                k: v / cl2dl
                for k, v in self.current_state["Cl"].items()
                if k != "ell"
            }
    # def _get_Cl(self, ell_factor, units="FIRASmuK2", lensed=True):
    #     pass
    # def get_Cl(self, ell_factor=False, units="FIRASmuK2"):
    #     return self._get_Cl(ell_factor=ell_factor, units=units, lensed=True)
