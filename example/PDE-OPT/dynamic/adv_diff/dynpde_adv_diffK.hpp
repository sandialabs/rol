// @HEADER
// *****************************************************************************
//               Rapid Optimization Library (ROL) Package
//
// Copyright 2014 NTESS and the ROL contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

/*! \file  pde.hpp
    \brief Implements the local PDE interface for the Poisson control problem.
*/

#ifndef PDEOPT_DYNAMIC_ADV_DIFFK_HPP
#define PDEOPT_DYNAMIC_ADV_DIFFK_HPP

#include "../../TOOLS/dynpdeK.hpp"
#include "../../TOOLS/feK.hpp"

#include "Intrepid2_HGRAD_QUAD_C1_FEM.hpp"
#include "Intrepid2_HGRAD_QUAD_C2_FEM.hpp"
#include "Intrepid2_DefaultCubatureFactory.hpp"
#include "Intrepid2_FunctionSpaceTools.hpp"
#include "Intrepid2_CellTools.hpp"

#include "ROL_Ptr.hpp"

#include "pde_adv_diffK.hpp"

template <class Real, class DeviceType>
class DynamicPDE_adv_diff : public DynamicPDE<Real,DeviceType> {
public:
  using scalar_view = Kokkos::DynRankView<Real, DeviceType>;
  using basis_ptr   = Intrepid2::BasisPtr<DeviceType, Real, Real>;
  using fe_type     = FE<Real,DeviceType>;
  using fst         = Intrepid2::FunctionSpaceTools<DeviceType>;
  using ct          = Intrepid2::CellTools<DeviceType>;
  using rst         = Intrepid2::RealSpaceTools<DeviceType>;

private:
  // Cell node information
  std::vector<std::vector<std::vector<int>>> bdryCellLocIds_;
  // Finite element definition
  ROL::Ptr<fe_type> fe_vol_;
  // Local degrees of freedom on boundary, for each side of the reference cell (first index).
  std::vector<std::vector<int>> fidx_;
  // Coordinates of degrees freedom on boundary cells.
  // Indexing:  [sideset number][local side id](cell number, value at dof)
  std::vector<std::vector<scalar_view>> bdryCellDofValues_;

  // Steady PDE without Dirichlet BC
  ROL::Ptr<PDE_adv_diff<Real,DeviceType>> pde_;
  Real theta_;
  Real useDBC_;

public:
  DynamicPDE_adv_diff(ROL::ParameterList &parlist) {
    pde_ = ROL::makePtr<PDE_adv_diff<Real,DeviceType>>(parlist);
    // Time-dependent coefficients
    theta_  = parlist.sublist("Time Discretization").get("Theta",1.0);
    useDBC_ = parlist.sublist("Problem").get("Use Dirichlet",false);
  }

  void residual(scalar_view & res,
                const ROL::TimeStamp<Real> & ts,
                const scalar_view uo_coeff,
                const scalar_view un_coeff,
                const scalar_view z_coeff = scalar_view(),
                const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    const Real one(1);
    // GET DIMENSIONS
    int c = fe_vol_->gradN().extent_int(0);
    int f = fe_vol_->gradN().extent_int(1);
    int p = fe_vol_->gradN().extent_int(2);
    // GET TIME STEP INFORMATION
    Real told = ts.t[0], tnew = ts.t[1], dt = tnew-told;
    // INITIALIZE STORAGE
    scalar_view pde("pde", c, f);
    scalar_view valU_eval("valU_eval", c, p);
    // COMPUTE OLD RESIDUAL
    pde_->setTime(told);
    pde_->residual(res,uo_coeff,z_coeff,z_param);
    // Integrate Uold * N
    fe_vol_->evaluateValue(valU_eval, uo_coeff);
    fst::integrate(pde,valU_eval,fe_vol_->NdetJ(),false);
    rst::scale(res, (one-theta_)*dt);
    rst::subtract(res, pde);
    // COMPUTE NEW RESIDUAL
    pde_->setTime(tnew);
    pde_->residual(pde,un_coeff,z_coeff,z_param);
    // Integrate Uold * N
    Kokkos::deep_copy(valU_eval,static_cast<Real>(0));
    fe_vol_->evaluateValue(valU_eval, un_coeff);
    fst::integrate(res,valU_eval,fe_vol_->NdetJ(),true);
    rst::scale(pde, theta_*dt);
    rst::add(res, pde);
    // APPLY DIRICHLET CONDITIONS
    if (useDBC_) {
      int numLocalSideIds = bdryCellLocIds_[0].size();
      for (int j = 0; j < numLocalSideIds; ++j) {
        int numCellsSide = bdryCellLocIds_[0][j].size();
        int numBdryDofs = fidx_[j].size();
        for (int k = 0; k < numCellsSide; ++k) {
          int cidx = bdryCellLocIds_[0][j][k];
          for (int l = 0; l < numBdryDofs; ++l) {
            res(cidx,fidx_[j][l])
              = un_coeff(cidx,fidx_[j][l]) - (bdryCellDofValues_[0][j])(k,fidx_[j][l]);
          }
        }
      }
    }
  }

  void Jacobian_uo(scalar_view & jac,
                   const ROL::TimeStamp<Real> & ts,
                   const scalar_view uo_coeff,
                   const scalar_view un_coeff,
                   const scalar_view z_coeff = scalar_view(),
                   const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    const Real one(1);
    // GET DIMENSIONS
    int c = fe_vol_->gradN().extent_int(0);
    int f = fe_vol_->gradN().extent_int(1);
    // GET TIME STEP INFORMATION
    Real told = ts.t[0], tnew = ts.t[1], dt = tnew-told;
    // INITILAIZE JACOBIAN
    scalar_view pde("pde", c, f, f);
    // COMPUTE OLD RESIDUAL
    pde_->setTime(told);
    pde_->Jacobian_1(jac,uo_coeff,z_coeff,z_param);
    // Integrate N * N
    fst::integrate(pde,fe_vol_->N(),fe_vol_->NdetJ(),false);
    rst::scale(jac, (one-theta_)*dt);
    rst::subtract(jac, pde);
    // APPLY DIRICHLET CONDITIONS
    if (useDBC_) {
      int numLocalSideIds = bdryCellLocIds_[0].size();
      for (int j = 0; j < numLocalSideIds; ++j) {
        int numCellsSide = bdryCellLocIds_[0][j].size();
        int numBdryDofs = fidx_[j].size();
        for (int k = 0; k < numCellsSide; ++k) {
          int cidx = bdryCellLocIds_[0][j][k];
          for (int l = 0; l < numBdryDofs; ++l) {
            //std::cout << "\n   j=" << j << "  l=" << l << "  " << fidx[j][l];
            for (int m = 0; m < f; ++m) {
              jac(cidx,fidx_[j][l],m) = static_cast<Real>(0);
            }
          }
        }
      }
    }
  }

  void Jacobian_un(scalar_view & jac,
                   const ROL::TimeStamp<Real> & ts,
                   const scalar_view uo_coeff,
                   const scalar_view un_coeff,
                   const scalar_view z_coeff = scalar_view(),
                   const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    // GET DIMENSIONS
    int c = fe_vol_->gradN().extent_int(0);
    int f = fe_vol_->gradN().extent_int(1);
    // GET TIME STEP INFORMATION
    Real told = ts.t[0], tnew = ts.t[1], dt = tnew-told;
    // INITILAIZE JACOBIAN
    jac = scalar_view("jac", c, f, f);
    scalar_view pde;
    // COMPUTE NEW RESIDUAL
    pde_->setTime(tnew);
    pde_->Jacobian_1(pde,un_coeff,z_coeff,z_param);
    // Integrate N * N
    fst::integrate(jac,fe_vol_->N(),fe_vol_->NdetJ(),false);
    rst::scale(pde, theta_*dt);
    rst::add(jac, pde);
    // APPLY DIRICHLET CONDITIONS
    if (useDBC_) {
      int numLocalSideIds = bdryCellLocIds_[0].size();
      for (int j = 0; j < numLocalSideIds; ++j) {
        int numCellsSide = bdryCellLocIds_[0][j].size();
        int numBdryDofs = fidx_[j].size();
        for (int k = 0; k < numCellsSide; ++k) {
          int cidx = bdryCellLocIds_[0][j][k];
          for (int l = 0; l < numBdryDofs; ++l) {
            //std::cout << "\n   j=" << j << "  l=" << l << "  " << fidx[j][l];
            for (int m = 0; m < f; ++m) {
              jac(cidx,fidx_[j][l],m) = static_cast<Real>(0);
            }
            jac(cidx,fidx_[j][l],fidx_[j][l]) = static_cast<Real>(1);
          }
        }
      }
    }
  }

  void Jacobian_zf(scalar_view & jac,
                   const ROL::TimeStamp<Real> & ts,
                   const scalar_view uo_coeff,
                   const scalar_view un_coeff,
                   const scalar_view z_coeff = scalar_view(),
                   const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    throw Exception::Zero(">>> (PDE_adv_diff::Jacobian_zf): Jacobian is zero.");
  }

  void Jacobian_zp(std::vector<scalar_view> & jac,
                   const ROL::TimeStamp<Real> & ts,
                   const scalar_view uo_coeff,
                   const scalar_view un_coeff,
                   const scalar_view z_coeff = scalar_view(),
                   const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    const Real one(1);
    // GET TIME STEP INFORMATION
    Real told = ts.t[0], tnew = ts.t[1], dt = tnew-told;
    // ADD CONTROL TERM TO RESIDUAL
    int size = z_param->size();
    std::vector<scalar_view> pde(size);
    // EVALUATE OLD COMPONENT
    pde_->setTime(told); 
    pde_->Jacobian_3(jac,uo_coeff,z_coeff,z_param);
    // EVALUATE NEW COMPONENT
    pde_->setTime(tnew);
    pde_->Jacobian_3(pde,un_coeff,z_coeff,z_param);
    for (int i = 0; i < size; ++i) {
      rst::scale(jac[i], (one-theta_)*dt);
      rst::scale(pde[i], theta_*dt);
      rst::add(jac[i], pde[i]);
      // APPLY DIRICHLET CONDITIONS
      if (useDBC_) {
        int numLocalSideIds = bdryCellLocIds_[0].size();
        for (int j = 0; j < numLocalSideIds; ++j) {
          int numCellsSide = bdryCellLocIds_[0][j].size();
          int numBdryDofs = fidx_[j].size();
          for (int k = 0; k < numCellsSide; ++k) {
            int cidx = bdryCellLocIds_[0][j][k];
            for (int l = 0; l < numBdryDofs; ++l) {
              (jac[i])(cidx,fidx_[j][l]) = static_cast<Real>(0);
            }
          }
        }
      }
    }
  }

  void Hessian_uo_uo(scalar_view & hess,
                     const ROL::TimeStamp<Real> & ts,
                     const scalar_view l_coeff,
                     const scalar_view uo_coeff,
                     const scalar_view un_coeff,
                     const scalar_view z_coeff = scalar_view(),
                     const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    throw Exception::Zero(">>> (PDE_adv_diff::Hessian_uo_uo): Hessian is zero.");
  }

  void Hessian_uo_un(scalar_view & hess,
                     const ROL::TimeStamp<Real> & ts,
                     const scalar_view l_coeff,
                     const scalar_view uo_coeff,
                     const scalar_view un_coeff,
                     const scalar_view z_coeff = scalar_view(),
                     const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    throw Exception::Zero(">>> (PDE_adv_diff::Hessian_uo_un): Hessian is zero.");
  }

  void Hessian_uo_zf(scalar_view & hess,
                     const ROL::TimeStamp<Real> & ts,
                     const scalar_view l_coeff,
                     const scalar_view uo_coeff,
                     const scalar_view un_coeff,
                     const scalar_view z_coeff = scalar_view(),
                     const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    throw Exception::Zero(">>> (PDE_adv_diff::Hessian_uo_zf): Hessian is zero.");
  }

  void Hessian_uo_zp(std::vector<scalar_view> & hess,
                     const ROL::TimeStamp<Real> & ts,
                     const scalar_view l_coeff,
                     const scalar_view uo_coeff,
                     const scalar_view un_coeff,
                     const scalar_view z_coeff = scalar_view(),
                     const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    throw Exception::Zero(">>> (PDE_adv_diff::Hessian_uo_zp): Hessian is zero.");
  }

  void Hessian_un_uo(scalar_view & hess,
                     const ROL::TimeStamp<Real> & ts,
                     const scalar_view l_coeff,
                     const scalar_view uo_coeff,
                     const scalar_view un_coeff,
                     const scalar_view z_coeff = scalar_view(),
                     const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    throw Exception::Zero(">>> (PDE_adv_diff::Hessian_un_uo): Hessian is zero.");
  }

  void Hessian_un_un(scalar_view & hess,
                     const ROL::TimeStamp<Real> & ts,
                     const scalar_view l_coeff,
                     const scalar_view uo_coeff,
                     const scalar_view un_coeff,
                     const scalar_view z_coeff = scalar_view(),
                     const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    throw Exception::Zero(">>> (PDE_adv_diff::Hessian_un_un): Hessian is zero.");
  }

  void Hessian_un_zf(scalar_view & hess,
                     const ROL::TimeStamp<Real> & ts,
                     const scalar_view l_coeff,
                     const scalar_view uo_coeff,
                     const scalar_view un_coeff,
                     const scalar_view z_coeff = scalar_view(),
                     const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    throw Exception::Zero(">>> (PDE_adv_diff::Hessian_un_zf): Hessian is zero.");
  }

  void Hessian_un_zp(std::vector<scalar_view> & hess,
                     const ROL::TimeStamp<Real> & ts,
                     const scalar_view l_coeff,
                     const scalar_view uo_coeff,
                     const scalar_view un_coeff,
                     const scalar_view z_coeff = scalar_view(),
                     const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    throw Exception::Zero(">>> (PDE_adv_diff::Hessian_un_zp): Hessian is zero.");
  }

  void Hessian_zf_uo(scalar_view & hess,
                     const ROL::TimeStamp<Real> & ts,
                     const scalar_view l_coeff,
                     const scalar_view uo_coeff,
                     const scalar_view un_coeff,
                     const scalar_view z_coeff = scalar_view(),
                     const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    throw Exception::Zero(">>> (PDE_adv_diff::Hessian_zf_uo): Hessian is zero.");
  }

  void Hessian_zf_un(scalar_view & hess,
                     const ROL::TimeStamp<Real> & ts,
                     const scalar_view l_coeff,
                     const scalar_view uo_coeff,
                     const scalar_view un_coeff,
                     const scalar_view z_coeff = scalar_view(),
                     const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    throw Exception::Zero(">>> (PDE_adv_diff::Hessian_zf_un): Hessian is zero.");
  }

  void Hessian_zf_zf(scalar_view & hess,
                     const ROL::TimeStamp<Real> & ts,
                     const scalar_view l_coeff,
                     const scalar_view uo_coeff,
                     const scalar_view un_coeff,
                     const scalar_view z_coeff = scalar_view(),
                     const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    throw Exception::Zero(">>> (PDE_adv_diff::Hessian_zf_zf): Hessian is zero.");
  }

  void Hessian_zf_zp(std::vector<scalar_view> & hess,
                     const ROL::TimeStamp<Real> & ts,
                     const scalar_view l_coeff,
                     const scalar_view uo_coeff,
                     const scalar_view un_coeff,
                     const scalar_view z_coeff = scalar_view(),
                     const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    throw Exception::Zero(">>> (PDE_adv_diff::Hessian_zf_zp): Hessian is zero.");
  }

  void Hessian_zp_uo(std::vector<scalar_view> & hess,
                     const ROL::TimeStamp<Real> & ts,
                     const scalar_view l_coeff,
                     const scalar_view uo_coeff,
                     const scalar_view un_coeff,
                     const scalar_view z_coeff = scalar_view(),
                     const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    throw Exception::Zero(">>> (PDE_adv_diff::Hessian_zp_uo): Hessian is zero.");
  }

  void Hessian_zp_un(std::vector<scalar_view> & hess,
                     const ROL::TimeStamp<Real> & ts,
                     const scalar_view l_coeff,
                     const scalar_view uo_coeff,
                     const scalar_view un_coeff,
                     const scalar_view z_coeff = scalar_view(),
                     const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    throw Exception::Zero(">>> (PDE_adv_diff::Hessian_zp_un): Hessian is zero.");
  }

  void Hessian_zp_zf(std::vector<scalar_view> & hess,
                     const ROL::TimeStamp<Real> & ts,
                     const scalar_view l_coeff,
                     const scalar_view uo_coeff,
                     const scalar_view un_coeff,
                     const scalar_view z_coeff = scalar_view(),
                     const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    throw Exception::Zero(">>> (PDE_adv_diff::Hessian_zp_zf): Hessian is zero.");
  }

  void Hessian_zp_zp(std::vector<std::vector<scalar_view>> & hess,
                     const ROL::TimeStamp<Real> & ts,
                     const scalar_view l_coeff,
                     const scalar_view uo_coeff,
                     const scalar_view un_coeff,
                     const scalar_view z_coeff = scalar_view(),
                     const ROL::Ptr<const std::vector<Real>> & z_param = ROL::nullPtr) {
    throw Exception::Zero(">>> (PDE_adv_diff::Hessian_zp_zp): Hessian is zero.");
  }

  void RieszMap_1(scalar_view & riesz) {
    pde_->RieszMap_1(riesz);
  }

  void RieszMap_2(scalar_view & riesz) {
    pde_->RieszMap_2(riesz);
  }

  std::vector<basis_ptr> getFields() {
    return pde_->getFields();
  }

  void setCellNodes(const scalar_view &volCellNodes,
                    const std::vector<std::vector<scalar_view>> &bdryCellNodes,
                    const std::vector<std::vector<std::vector<int>>> &bdryCellLocIds) {
    pde_->setCellNodes(volCellNodes,bdryCellNodes,bdryCellLocIds);
    bdryCellLocIds_ = bdryCellLocIds;
    // Finite element definition.
    fe_vol_ = pde_->getFE();
    if (useDBC_) {
      // Set local boundary DOFs.
      fidx_ = fe_vol_->getBoundaryDofs();
      // Compute Dirichlet values at DOFs.
      int d = pde_->getFields()[0]->getBaseCellTopology().getDimension();
      int numSidesets = bdryCellLocIds_.size();
      bdryCellDofValues_.resize(numSidesets);
      for (int i=0; i<numSidesets; ++i) {
        int numLocSides = bdryCellLocIds_[i].size();
        bdryCellDofValues_[i].resize(numLocSides);
        for (int j=0; j<numLocSides; ++j) {
          int c = bdryCellLocIds_[i][j].size();
          int f = pde_->getFields()[0]->getCardinality();
          bdryCellDofValues_[i][j] = scalar_view("bdryCellDofValues", c, f);
          scalar_view coords("coords", c, f, d);
          if (c > 0) {
            fe_vol_->computeDofCoords(coords, bdryCellNodes[i][j]);
          }
          for (int k=0; k<c; ++k) {
            for (int l=0; l<f; ++l) {
              std::vector<Real> dofpoint(d);
              for (int m=0; m<d; ++m) {
                dofpoint[m] = coords(k, l, m);
              }
              (bdryCellDofValues_[i][j])(k, l) = evaluateDirichlet(dofpoint, i, j);
            }
          }
        }
      }
    }
  }

  const ROL::Ptr<fe_type> getFE(void) const {
    return fe_vol_;
  }

private:
  Real evaluateDirichlet(const std::vector<Real> & coords, int sideset, int locSideId) const {
    return static_cast<Real>(0);
  }
}; // DynamicPDE_adv_diff

#endif
