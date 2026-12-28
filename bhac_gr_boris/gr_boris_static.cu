struct MetricValues {
  double alpha;
  double beta0;
  double hi00, hi02, hi11, hi22;
  double hc00, hc02, hc11, hc22;
  double l00, l11, l20, l22;
};

// Crossing a spherical polar axis is a coordinate event, not a numerical
// failure.  Reflect theta into the physical domain, rotate phi by pi, and
// reverse the covariant polar momentum.  The azimuthal interpolator wraps phi.
__device__ __forceinline__ bool apply_polar_axis(
    double &x2, double &x3, double &u2, const double x2_min,
    const double x2_max) {
  bool crossed = false;
  while (x2 < x2_min || x2 > x2_max) {
    if (x2 < x2_min) x2 = 2.0 * x2_min - x2;
    else x2 = 2.0 * x2_max - x2;
    x3 += 3.141592653589793238462643383279502884;
    u2 = -u2;
    crossed = true;
  }
  return crossed;
}

__device__ __forceinline__ void metric_values(
    const double x1, const double x2, const double spin, const double r0,
    const double hslope, MetricValues &m) {
  const double r = r0 + exp(x1);
  const double ex = exp(x1);
  const double theta = x2 + 0.5 * hslope * sin(2.0 * x2);
  const double cost = cos(theta);
  const double sint = sin(theta);
  const double cos2 = cost * cost;
  const double rho2 = r * r + spin * spin * cos2;
  const double denom_alpha = r * (2.0 + r) + spin * spin * cos2;
  const double denom = spin * spin + 2.0 * r * r + spin * spin * cos(2.0 * theta);

  m.alpha = sqrt(rho2 / denom_alpha);
  m.beta0 = 2.0 * r / (ex * denom_alpha);
  m.hi00 = 2.0 * exp(-2.0 * x1) *
      (-r / (2.0 * r + rho2) + (spin * spin + r * r) / denom);
  m.hi02 = 2.0 * spin * exp(-x1) / denom;
  const double theta_jac = 1.0 + hslope * cos(2.0 * x2);
  m.hi11 = 1.0 / (rho2 * theta_jac * theta_jac);
  m.hi22 = 1.0 /
      (sint * sint * (spin * spin + r * r - spin * spin * sint * sint));

  const double det = m.hi00 * m.hi22 - m.hi02 * m.hi02;
  m.hc00 = m.hi22 / det;
  m.hc02 = -m.hi02 / det;
  m.hc11 = 1.0 / m.hi11;
  m.hc22 = m.hi00 / det;
  m.l00 = sqrt(m.hc00);
  m.l11 = sqrt(m.hc11);
  m.l20 = m.hc02 / m.l00;
  m.l22 = sqrt(fmax(m.hc22 - m.l20 * m.l20, 0.0));
}

__device__ __forceinline__ double dot_contrav_metric(
    const MetricValues &m, const double a0, const double a1, const double a2,
    const double b0, const double b1, const double b2) {
  return a0 * (m.hc00 * b0 + m.hc02 * b2) + a1 * m.hc11 * b1 +
         a2 * (m.hc02 * b0 + m.hc22 * b2);
}

__device__ __forceinline__ double dot_cov_metric(
    const MetricValues &m, const double a0, const double a1, const double a2,
    const double b0, const double b1, const double b2) {
  return a0 * (m.hi00 * b0 + m.hi02 * b2) + a1 * m.hi11 * b1 +
         a2 * (m.hi02 * b0 + m.hi22 * b2);
}

__device__ __forceinline__ void cov_to_tetrad(
    const MetricValues &m, const double c0, const double c1, const double c2,
    double &t0, double &t1, double &t2) {
  t0 = c0 / m.l00;
  t1 = c1 / m.l11;
  t2 = (c2 - m.l20 * t0) / m.l22;
}

__device__ __forceinline__ void tetrad_to_cov(
    const MetricValues &m, const double t0, const double t1, const double t2,
    double &c0, double &c1, double &c2) {
  c0 = m.l00 * t0;
  c1 = m.l11 * t1;
  c2 = m.l20 * t0 + m.l22 * t2;
}

__device__ __forceinline__ void contra_to_tetrad(
    const MetricValues &m, const double c0, const double c1, const double c2,
    double &t0, double &t1, double &t2) {
  t0 = m.l00 * c0 + m.l20 * c2;
  t1 = m.l11 * c1;
  t2 = m.l22 * c2;
}

#if defined(TRACER_DIAGNOSTICS)
__device__ __forceinline__ double energy_at_infinity(
    const double x1, const double x2, const double u0, const double u1,
    const double u2, const double spin, const double r0,
    const double hslope) {
  MetricValues m;
  metric_values(x1, x2, spin, r0, hslope, m);
  const double gamma = sqrt(1.0 +
      dot_cov_metric(m, u0, u1, u2, u0, u1, u2));
  return m.alpha * gamma - m.beta0 * u0;
}
#endif

__device__ __forceinline__ long field_index(
    const int i, const int j, const int k, const int ny, const int nz) {
  return (static_cast<long>(i) * ny + j) * nz + k;
}

__device__ __forceinline__ double interpolate_field(
    const float *field, const double x1, const double x2, const double x3,
    const int nx, const int ny, const int nz, const double x1_min,
    const double x1_max, const double x2_min, const double x2_max,
    const double x3_min, const double x3_max) {
  const double dx = (x1_max - x1_min) / (nx - 1);
  const double dy = (x2_max - x2_min) / (ny - 1);
  const double dz = (x3_max - x3_min) / (nz - 1);
  const double fx = (x1 - x1_min) / dx;
  const double fy = (x2 - x2_min) / dy;
  if (!(fx >= 0.0 && fx <= nx - 1.0 && fy >= 0.0 && fy <= ny - 1.0)) {
    return 0.0;
  }
  int i = min(static_cast<int>(floor(fx)), nx - 2);
  int j = min(static_cast<int>(floor(fy)), ny - 2);
  const double wx = fx - i;
  const double wy = fy - j;
  const double period = nz * dz;
  double wrapped = fmod(x3 - x3_min, period);
  if (wrapped < 0.0) wrapped += period;
  const double fz = wrapped / dz;
  const int k = static_cast<int>(floor(fz)) % nz;
  const int kp = (k + 1) % nz;
  const double wz = fz - floor(fz);

  const double c000 = field[field_index(i, j, k, ny, nz)];
  const double c100 = field[field_index(i + 1, j, k, ny, nz)];
  const double c010 = field[field_index(i, j + 1, k, ny, nz)];
  const double c110 = field[field_index(i + 1, j + 1, k, ny, nz)];
  const double c001 = field[field_index(i, j, kp, ny, nz)];
  const double c101 = field[field_index(i + 1, j, kp, ny, nz)];
  const double c011 = field[field_index(i, j + 1, kp, ny, nz)];
  const double c111 = field[field_index(i + 1, j + 1, kp, ny, nz)];
  const double c00 = c000 * (1.0 - wx) + c100 * wx;
  const double c10 = c010 * (1.0 - wx) + c110 * wx;
  const double c01 = c001 * (1.0 - wx) + c101 * wx;
  const double c11 = c011 * (1.0 - wx) + c111 * wx;
  const double c0 = c00 * (1.0 - wy) + c10 * wy;
  const double c1 = c01 * (1.0 - wy) + c11 * wy;
  return c0 * (1.0 - wz) + c1 * wz;
}

__device__ __forceinline__ void reconstruct_fields(
    const float *u1, const float *u2, const float *u3, const float *b1,
    const float *b2, const float *b3, const double x1, const double x2,
    const double x3, const int nx, const int ny, const int nz,
    const double x1_min, const double x1_max, const double x2_min,
    const double x2_max, const double x3_min, const double x3_max,
    const MetricValues &m, const double force_scale, double &e0, double &e1,
    double &e2, double &bt0, double &bt1, double &bt2) {
  const double uc0 = interpolate_field(u1, x1, x2, x3, nx, ny, nz, x1_min,
      x1_max, x2_min, x2_max, x3_min, x3_max);
  const double uc1 = interpolate_field(u2, x1, x2, x3, nx, ny, nz, x1_min,
      x1_max, x2_min, x2_max, x3_min, x3_max);
  const double uc2 = interpolate_field(u3, x1, x2, x3, nx, ny, nz, x1_min,
      x1_max, x2_min, x2_max, x3_min, x3_max);
  const double bc0 = interpolate_field(b1, x1, x2, x3, nx, ny, nz, x1_min,
      x1_max, x2_min, x2_max, x3_min, x3_max);
  const double bc1 = interpolate_field(b2, x1, x2, x3, nx, ny, nz, x1_min,
      x1_max, x2_min, x2_max, x3_min, x3_max);
  const double bc2 = interpolate_field(b3, x1, x2, x3, nx, ny, nz, x1_min,
      x1_max, x2_min, x2_max, x3_min, x3_max);

  const double gamma = sqrt(1.0 + dot_cov_metric(m, uc0, uc1, uc2, uc0, uc1, uc2));
  const double vc0 = (m.hi00 * uc0 + m.hi02 * uc2) / gamma;
  const double vc1 = m.hi11 * uc1 / gamma;
  const double vc2 = (m.hi02 * uc0 + m.hi22 * uc2) / gamma;
  double vt0, vt1, vt2;
  contra_to_tetrad(m, vc0, vc1, vc2, vt0, vt1, vt2);
  contra_to_tetrad(m, bc0, bc1, bc2, bt0, bt1, bt2);
  e0 = -(vt1 * bt2 - vt2 * bt1) * force_scale;
  e1 = -(vt2 * bt0 - vt0 * bt2) * force_scale;
  e2 = -(vt0 * bt1 - vt1 * bt0) * force_scale;
  bt0 *= force_scale;
  bt1 *= force_scale;
  bt2 *= force_scale;
}

__device__ __forceinline__ void boris_update(
    double &u0, double &u1, double &u2, const double e0, const double e1,
    const double e2, const double b0, const double b1, const double b2,
    const double substep_dt) {
  const double k = 0.5 * substep_dt;
  const double n0 = u0 + k * e0;
  const double n1 = u1 + k * e1;
  const double n2 = u2 + k * e2;
  const double gamma = sqrt(1.0 + n0 * n0 + n1 * n1 + n2 * n2);
  const double t0 = k * b0 / gamma;
  const double t1 = k * b1 / gamma;
  const double t2 = k * b2 / gamma;
  const double sscale = 2.0 / (1.0 + t0 * t0 + t1 * t1 + t2 * t2);
  const double s0 = sscale * t0;
  const double s1 = sscale * t1;
  const double s2 = sscale * t2;
  const double cx0 = n1 * t2 - n2 * t1;
  const double cx1 = n2 * t0 - n0 * t2;
  const double cx2 = n0 * t1 - n1 * t0;
  const double p0 = n0 + cx0;
  const double p1 = n1 + cx1;
  const double p2 = n2 + cx2;
  u0 = n0 + (p1 * s2 - p2 * s1) + k * e0;
  u1 = n1 + (p2 * s0 - p0 * s2) + k * e1;
  u2 = n2 + (p0 * s1 - p1 * s0) + k * e2;
}

__device__ __forceinline__ bool momentum_curvature_update(
    const double x1, const double x2, double &u0, double &u1, double &u2,
    const double dt, const double spin, const double r0, const double hslope,
    const double tolerance, const int max_iterations, int &iterations) {
  MetricValues m, mrp, mrm, mtp, mtm;
  metric_values(x1, x2, spin, r0, hslope, m);
  const double eps = 1.0e-3;
  metric_values(x1 + eps, x2, spin, r0, hslope, mrp);
  metric_values(x1 - eps, x2, spin, r0, hslope, mrm);
  metric_values(x1, x2 + eps, spin, r0, hslope, mtp);
  metric_values(x1, x2 - eps, spin, r0, hslope, mtm);
  const double base0 = u0, base1 = u1, base2 = u2;
  double old0 = u0, old1 = u1, old2 = u2;
  for (int it = 0; it < max_iterations; ++it) {
    const double mid0 = 0.5 * (base0 + old0);
    const double mid1 = 0.5 * (base1 + old1);
    const double mid2 = 0.5 * (base2 + old2);
    const double gamma = sqrt(1.0 + dot_cov_metric(m, mid0, mid1, mid2, mid0, mid1, mid2));
    double next[3];
    for (int d = 0; d < 3; ++d) {
      double da = 0.0, db = 0.0, dh00 = 0.0, dh02 = 0.0, dh11 = 0.0, dh22 = 0.0;
      if (d < 2) {
        const MetricValues &plus = d == 0 ? mrp : mtp;
        const MetricValues &minus = d == 0 ? mrm : mtm;
        da = (plus.alpha - minus.alpha) / (2.0 * eps);
        db = (plus.beta0 - minus.beta0) / (2.0 * eps);
        dh00 = (plus.hi00 - minus.hi00) / (2.0 * eps);
        dh02 = (plus.hi02 - minus.hi02) / (2.0 * eps);
        dh11 = (plus.hi11 - minus.hi11) / (2.0 * eps);
        dh22 = (plus.hi22 - minus.hi22) / (2.0 * eps);
      }
      const double first = -gamma * da;
      const double second = mid0 * db;
      const double contraction = mid0 * mid0 * dh00 + 2.0 * mid0 * mid2 * dh02 +
                                 mid1 * mid1 * dh11 + mid2 * mid2 * dh22;
      const double third = -m.alpha * contraction / (2.0 * gamma);
      next[d] = (d == 0 ? base0 : (d == 1 ? base1 : base2)) + dt * (first + second + third);
    }
    const double d0 = next[0] - old0, d1 = next[1] - old1, d2 = next[2] - old2;
    const double numerator = sqrt(fmax(dot_cov_metric(m, d0, d1, d2, d0, d1, d2), 0.0));
    const double denominator = sqrt(fmax(dot_cov_metric(m, old0, old1, old2, old0, old1, old2), 0.0));
    const double error = denominator > 0.0 ? numerator / denominator : (numerator == 0.0 ? 0.0 : 1.0e300);
    old0 = next[0]; old1 = next[1]; old2 = next[2];
    iterations = it + 1;
    if (!isfinite(error)) return false;
    if (error <= tolerance) {
      u0 = old0; u1 = old1; u2 = old2;
      return true;
    }
  }
  return false;
}

__device__ __forceinline__ bool position_update(
    double &x1, double &x2, double &x3, const double u0, const double u1,
    const double u2, const double dt, const double spin, const double r0,
    const double hslope, const double tolerance, const int max_iterations,
    int &iterations) {
  const double base0 = x1, base1 = x2, base2 = x3;
  double old0 = x1, old1 = x2, old2 = x3;
  for (int it = 0; it < max_iterations; ++it) {
    const double mid0 = 0.5 * (base0 + old0);
    const double mid1 = 0.5 * (base1 + old1);
    MetricValues m;
    metric_values(mid0, mid1, spin, r0, hslope, m);
    const double gamma = sqrt(1.0 + dot_cov_metric(m, u0, u1, u2, u0, u1, u2));
    const double v0 = m.alpha * (m.hi00 * u0 + m.hi02 * u2) / gamma - m.beta0;
    const double v1 = m.alpha * m.hi11 * u1 / gamma;
    const double v2 = m.alpha * (m.hi02 * u0 + m.hi22 * u2) / gamma;
    const double next0 = base0 + dt * v0;
    const double next1 = base1 + dt * v1;
    const double next2 = base2 + dt * v2;
    MetricValues me;
    metric_values(0.5 * (old0 + next0), 0.5 * (old1 + next1), spin, r0, hslope, me);
    const double d0 = next0 - old0, d1 = next1 - old1, d2 = next2 - old2;
    const double numerator = sqrt(fmax(dot_contrav_metric(me, d0, d1, d2, d0, d1, d2), 0.0));
    const double denominator = sqrt(fmax(dot_contrav_metric(me, old0, old1, old2, old0, old1, old2), 0.0));
    const double error = denominator > 0.0 ? numerator / denominator : (numerator == 0.0 ? 0.0 : 1.0e300);
    old0 = next0; old1 = next1; old2 = next2;
    iterations = it + 1;
    if (!isfinite(error)) return false;
    if (error <= tolerance) {
      x1 = old0; x2 = old1; x3 = old2;
      return true;
    }
  }
  return false;
}

extern "C" __global__ void advance_static_gr_boris(
    double *x, double *u, signed char *status, double *termination_time,
    double *termination_x, double *termination_u, int *max_iter_u,
    int *max_iter_x, long long *accepted_steps, double *max_omega_dt,
    double *max_cell_fraction,
#if defined(TRACER_DIAGNOSTICS)
    double *diag_initial_einf, double *diag_final_einf,
    double *diag_em_work, double *diag_geometry_work,
    double *diag_positive_em_work, double *diag_negative_em_work,
#endif
    const float *field_u1, const float *field_u2,
    const float *field_u3, const float *field_b1, const float *field_b2,
    const float *field_b3, const int npart, const int nsteps,
    const long long start_step, const double dt, const double force_scale,
    const double spin, const double r0, const double hslope, const int nx,
    const int ny, const int nz, const double x1_min, const double x1_max,
    const double x2_min, const double x2_max, const double x3_min,
    const double x3_max, const double r_cut, const double r_escape,
    const double tolerance, const int max_iterations) {
  const int p = blockDim.x * blockIdx.x + threadIdx.x;
  if (p >= npart || status[p] != 0) return;
  double px0 = x[3 * p], px1 = x[3 * p + 1], px2 = x[3 * p + 2];
  double pu0 = u[3 * p], pu1 = u[3 * p + 1], pu2 = u[3 * p + 2];
  int local_max_u = 0, local_max_x = 0;
#if defined(TRACER_DIAGNOSTICS)
  double local_initial_einf = diag_initial_einf[p];
  double local_final_einf = diag_final_einf[p];
  double local_em_work = diag_em_work[p];
  double local_geometry_work = diag_geometry_work[p];
  double local_positive_em_work = diag_positive_em_work[p];
  double local_negative_em_work = diag_negative_em_work[p];
#endif

  for (int step = 0; step < nsteps; ++step) {
    const double old_x0 = px0, old_x1 = px1, old_x2 = px2;
#if defined(TRACER_DIAGNOSTICS)
    const double energy0 = energy_at_infinity(
        px0, px1, pu0, pu1, pu2, spin, r0, hslope);
#endif
    bool crossed_polar_axis = false;
    int iter_x_first = 0;
    if (!position_update(px0, px1, px2, pu0, pu1, pu2, 0.5 * dt, spin, r0,
                         hslope, tolerance, max_iterations, iter_x_first)) {
      status[p] = 3;
      termination_time[p] = static_cast<double>(start_step + step) * dt;
      break;
    }
    crossed_polar_axis |= apply_polar_axis(px1, px2, pu1, x2_min, x2_max);
    local_max_x = max(local_max_x, iter_x_first);
    MetricValues m;
    metric_values(px0, px1, spin, r0, hslope, m);
    double et0, et1, et2, bt0, bt1, bt2;
    reconstruct_fields(field_u1, field_u2, field_u3, field_b1, field_b2,
        field_b3, px0, px1, px2, nx, ny, nz, x1_min, x1_max, x2_min,
        x2_max, x3_min, x3_max, m, force_scale, et0, et1, et2, bt0, bt1, bt2);
#if defined(TRACER_DIAGNOSTICS)
    const double energy1 = energy_at_infinity(
        px0, px1, pu0, pu1, pu2, spin, r0, hslope);
#endif

    double ut0, ut1, ut2;
    cov_to_tetrad(m, pu0, pu1, pu2, ut0, ut1, ut2);
    // Eulerian fields require the local normal-observer time at the drift midpoint.
    const double em_half_dt = 0.5 * dt * m.alpha;
    boris_update(ut0, ut1, ut2, et0, et1, et2, bt0, bt1, bt2, em_half_dt);
    tetrad_to_cov(m, ut0, ut1, ut2, pu0, pu1, pu2);
#if defined(TRACER_DIAGNOSTICS)
    const double energy2 = energy_at_infinity(
        px0, px1, pu0, pu1, pu2, spin, r0, hslope);
#endif

    int iter_u = 0;
    if (!momentum_curvature_update(px0, px1, pu0, pu1, pu2, dt, spin, r0,
                                   hslope, tolerance, max_iterations, iter_u)) {
      status[p] = 3;
      termination_time[p] = static_cast<double>(start_step + step) * dt;
      break;
    }
    local_max_u = max(local_max_u, iter_u);
#if defined(TRACER_DIAGNOSTICS)
    const double energy3 = energy_at_infinity(
        px0, px1, pu0, pu1, pu2, spin, r0, hslope);
#endif
    cov_to_tetrad(m, pu0, pu1, pu2, ut0, ut1, ut2);
    boris_update(ut0, ut1, ut2, et0, et1, et2, bt0, bt1, bt2, em_half_dt);
    tetrad_to_cov(m, ut0, ut1, ut2, pu0, pu1, pu2);
#if defined(TRACER_DIAGNOSTICS)
    const double energy4 = energy_at_infinity(
        px0, px1, pu0, pu1, pu2, spin, r0, hslope);
#endif

    int iter_x = 0;
    if (!position_update(px0, px1, px2, pu0, pu1, pu2, 0.5 * dt, spin, r0,
                         hslope, tolerance, max_iterations, iter_x)) {
      status[p] = 3;
      termination_time[p] = static_cast<double>(start_step + step) * dt;
      break;
    }
    crossed_polar_axis |= apply_polar_axis(px1, px2, pu1, x2_min, x2_max);
    local_max_x = max(local_max_x, iter_x);
#if defined(TRACER_DIAGNOSTICS)
    const double energy5 = energy_at_infinity(
        px0, px1, pu0, pu1, pu2, spin, r0, hslope);
    const double em_delta = (energy2 - energy1) + (energy4 - energy3);
    const double geometry_delta =
        (energy1 - energy0) + (energy3 - energy2) + (energy5 - energy4);
    if (!isfinite(local_initial_einf)) local_initial_einf = energy0;
    local_final_einf = energy5;
    local_em_work += em_delta;
    local_geometry_work += geometry_delta;
    local_positive_em_work += fmax(em_delta, 0.0);
    local_negative_em_work += fmin(em_delta, 0.0);
#endif
    accepted_steps[p] += 1LL;
    const double particle_gamma = sqrt(1.0 + dot_cov_metric(m, pu0, pu1, pu2, pu0, pu1, pu2));
    const double bnorm = sqrt(bt0 * bt0 + bt1 * bt1 + bt2 * bt2);
    max_omega_dt[p] = fmax(max_omega_dt[p], bnorm * dt / fmax(particle_gamma, 1.0));
    const double dx1 = (x1_max - x1_min) / (nx - 1);
    const double dx2 = (x2_max - x2_min) / (ny - 1);
    const double dx3 = (x3_max - x3_min) / (nz - 1);
    // A polar-axis crossing changes the spherical chart by phi += pi.  Remove
    // that topological jump from the displacement diagnostic; it is not a
    // physical traversal of ~nz/2 azimuthal cells.
    const double delta_phi = crossed_polar_axis
        ? remainder(px2 - old_x2, 3.141592653589793238462643383279502884)
        : remainder(px2 - old_x2, 2.0 * 3.141592653589793238462643383279502884);
    const double cell_fraction = fmax(fabs(px0 - old_x0) / dx1,
        fmax(fabs(px1 - old_x1) / dx2, fabs(delta_phi) / dx3));
    max_cell_fraction[p] = fmax(max_cell_fraction[p], cell_fraction);
    const double radius = r0 + exp(px0);
    signed char new_status = 0;
    if (!(isfinite(px0) && isfinite(px1) && isfinite(px2) && isfinite(pu0) &&
          isfinite(pu1) && isfinite(pu2))) new_status = 3;
    else if (r_cut > 0.0 && radius < r_cut) new_status = 1;
    else if (r_escape > 0.0 && radius > r_escape) new_status = 2;
    if (new_status != 0) {
      status[p] = new_status;
      termination_time[p] = (static_cast<double>(start_step + step + 1)) * dt;
      termination_x[3 * p] = px0;
      termination_x[3 * p + 1] = px1;
      termination_x[3 * p + 2] = px2;
      termination_u[3 * p] = pu0;
      termination_u[3 * p + 1] = pu1;
      termination_u[3 * p + 2] = pu2;
      break;
    }
  }
  x[3 * p] = px0; x[3 * p + 1] = px1; x[3 * p + 2] = px2;
  u[3 * p] = pu0; u[3 * p + 1] = pu1; u[3 * p + 2] = pu2;
  max_iter_u[p] = max(max_iter_u[p], local_max_u);
  max_iter_x[p] = max(max_iter_x[p], local_max_x);
#if defined(TRACER_DIAGNOSTICS)
  diag_initial_einf[p] = local_initial_einf;
  diag_final_einf[p] = local_final_einf;
  diag_em_work[p] = local_em_work;
  diag_geometry_work[p] = local_geometry_work;
  diag_positive_em_work[p] = local_positive_em_work;
  diag_negative_em_work[p] = local_negative_em_work;
#endif
}
