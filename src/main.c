#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fitsio.h>
#include <cblas.h>
#include <lapacke.h>
#include <math.h>

// Helper to check FITS errors
void check_fits_error(int status) {
    if (status) {
        fits_report_error(stderr, status);
        exit(status);
    }
}

// Structure to hold data
typedef struct {
    double *data;
    int nt;
    int npix;
    int nx, ny;
} Dataset;

typedef struct {
    double *scores; // T x n_comp (Row-major: t varies slowest)
    double *components; // n_comp x Npix (eigenvectors/loadings)
    double *mean; // Npix
    int n_comp;
    int nt;
    int npix;

    double *cov_pca; // n_comp x n_comp
} PCA_Result;

void read_fits(const char *filename, Dataset *ds) {
    fitsfile *fptr;
    int status = 0;
    int naxis;
    long naxes[3] = {1, 1, 1};

    fits_open_file(&fptr, filename, READONLY, &status);
    check_fits_error(status);

    fits_get_img_dim(fptr, &naxis, &status);
    fits_get_img_size(fptr, 3, naxes, &status);
    check_fits_error(status);

    if (naxis == 3) {
        ds->nx = naxes[0];
        ds->ny = naxes[1];
        ds->nt = naxes[2];
    } else if (naxis == 2) {
        ds->nx = naxes[0];
        ds->ny = naxes[1];
        ds->nt = 1;
    } else {
        fprintf(stderr, "Unsupported naxis %d\n", naxis);
        exit(1);
    }

    ds->npix = ds->nx * ds->ny;
    long nelements = ds->nt * ds->npix;

    ds->data = (double *)malloc(nelements * sizeof(double));
    int anynul;
    fits_read_img(fptr, TDOUBLE, 1, nelements, NULL, ds->data, &anynul, &status);
    check_fits_error(status);

    fits_close_file(fptr, &status);
    check_fits_error(status);

    printf("Read %s: %d frames, %d pixels\n", filename, ds->nt, ds->npix);
}

void write_fits(const char *filename, double *data, int naxis, long *naxes) {
    fitsfile *fptr;
    int status = 0;
    long nelements = 1;
    for (int i = 0; i < naxis; i++) nelements *= naxes[i];

    fits_create_file(&fptr, filename, &status);
    if (status == FILE_NOT_CREATED) {
        status = 0;
        fits_open_file(&fptr, filename, READWRITE, &status);
        fits_delete_file(fptr, &status);
        fits_create_file(&fptr, filename, &status);
    }
    check_fits_error(status);

    fits_create_img(fptr, DOUBLE_IMG, naxis, naxes, &status);
    fits_write_img(fptr, TDOUBLE, 1, nelements, data, &status);
    fits_close_file(fptr, &status);
    check_fits_error(status);
    printf("Written %s\n", filename);
}

void free_dataset(Dataset *ds) {
    if (ds->data) free(ds->data);
}

// Perform PCA
void perform_pca(Dataset *ds, int n_comp, PCA_Result *pca_out) {
    int nt = ds->nt;
    int npix = ds->npix;
    int min_dim = (nt < npix) ? nt : npix;

    if (n_comp > min_dim) n_comp = min_dim;

    pca_out->nt = nt;
    pca_out->npix = npix;
    pca_out->n_comp = n_comp;
    pca_out->mean = (double *)calloc(npix, sizeof(double));
    pca_out->scores = (double *)malloc(nt * n_comp * sizeof(double));
    pca_out->components = (double *)malloc(n_comp * npix * sizeof(double));
    pca_out->cov_pca = (double *)calloc(n_comp * n_comp, sizeof(double));

    // 1. Compute Mean
    for (int t = 0; t < nt; t++) {
        for (int i = 0; i < npix; i++) {
            pca_out->mean[i] += ds->data[t * npix + i];
        }
    }
    for (int i = 0; i < npix; i++) {
        pca_out->mean[i] /= nt;
    }

    // 2. Center Data
    double *centered = (double *)malloc(nt * npix * sizeof(double));
    for (int t = 0; t < nt; t++) {
        for (int i = 0; i < npix; i++) {
            centered[t * npix + i] = ds->data[t * npix + i] - pca_out->mean[i];
        }
    }

    // 3. SVD
    double *S = (double *)malloc(min_dim * sizeof(double));
    double *U = (double *)malloc(nt * nt * sizeof(double));
    double *Vt = (double *)malloc(min_dim * npix * sizeof(double));
    double *superb = (double *)malloc((min_dim - 1) * sizeof(double));

    int info = LAPACKE_dgesvd(LAPACK_ROW_MAJOR, 'S', 'S', nt, npix, centered, npix, S, U, min_dim, Vt, npix, superb);

    if (info > 0) {
        fprintf(stderr, "SVD failed\n");
        exit(1);
    }

    // 4. Extract
    for (int t = 0; t < nt; t++) {
        for (int k = 0; k < n_comp; k++) {
            pca_out->scores[t * n_comp + k] = U[t * min_dim + k] * S[k];
        }
    }

    for (int k = 0; k < n_comp; k++) {
        for (int i = 0; i < npix; i++) {
            pca_out->components[k * npix + i] = Vt[k * npix + i];
        }
    }

    free(centered);
    free(S);
    free(U);
    free(Vt);
    free(superb);
    printf("PCA done. Kept %d components.\n", n_comp);
}

void propagate_covariance(Dataset *cov_in, PCA_Result *pca) {
    // Sigma_pca = W * Sigma_in * W^T
    int n = pca->n_comp;
    int p = pca->npix;

    double *temp = (double *)malloc(n * p * sizeof(double));

    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                n, p, p, 1.0, pca->components, p, cov_in->data, p, 0.0, temp, p);

    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                n, n, p, 1.0, temp, p, pca->components, p, 0.0, pca->cov_pca, n);

    free(temp);
    printf("Covariance propagated to PCA space (%dx%d)\n", n, n);
}

void fit_quadratic(PCA_Result *pcaA, PCA_Result *pcaB) {
    int nA = pcaA->n_comp;
    int nB = pcaB->n_comp;
    int T = pcaA->nt;

    int n_quad = nA * (nA + 1) / 2;
    int M = 1 + nA + n_quad;

    // Design matrix D (T x M)
    double *D = (double *)malloc(T * M * sizeof(double));
    // Copy of D for covariance calc
    double *D_copy = (double *)malloc(T * M * sizeof(double));

    for (int t = 0; t < T; t++) {
        double *row = &D[t * M];
        int col = 0;

        // Constant
        row[col++] = 1.0;

        // Linear
        for (int i = 0; i < nA; i++) {
            row[col++] = pcaA->scores[t * nA + i];
        }

        // Quadratic
        for (int i = 0; i < nA; i++) {
            for (int j = i; j < nA; j++) {
                row[col++] = pcaA->scores[t * nA + i] * pcaA->scores[t * nA + j];
            }
        }
    }
    memcpy(D_copy, D, T * M * sizeof(double));

    // Y (T x nB)
    // Allocate max(T, M) * nB to ensure space for solution if M > T
    int max_dim = (T > M) ? T : M;
    double *Y = (double *)malloc(max_dim * nB * sizeof(double));
    // Copy input data (T rows)
    memcpy(Y, pcaB->scores, T * nB * sizeof(double));

    // Solve D * Beta = Y
    // ldb must be >= nrhs. Here nrhs = nB.
    // In Row Major, 'Y' (B) is stored as (max_dim x nB). The leading dimension is nB.
    // LAPACKE_dgels(layout, trans, m, n, nrhs, a, lda, b, ldb)
    // m=T, n=M.
    int info = LAPACKE_dgels(LAPACK_ROW_MAJOR, 'N', T, M, nB, D, M, Y, nB);

    if (info != 0) {
        fprintf(stderr, "Least squares failed: %d\n", info);
        exit(1);
    }

    double *Beta = Y; // M x nB

    // Allocate outputs
    double *offset = (double *)malloc(nB * sizeof(double));
    double *deriv1 = (double *)malloc(nA * nB * sizeof(double)); // nB x nA usually? Prompt says nA x nB.
    // Wait, prompt says: "dimension nA x nB". This probably means nA rows, nB columns.
    // Or derivative of vector B w.r.t vector A -> Jacobian is nB x nA.
    // If it says nA x nB, maybe it means Transpose?
    // Let's store as nA x nB (RowMajor: row 0 is deriv of all components wrt A_0).
    // "Vector B derivatives against vector A" -> dB_j / dA_i.

    double *deriv2 = (double *)malloc(nA * nA * nB * sizeof(double)); // nA x nA x nB

    for (int k = 0; k < nB; k++) {
        int row = 0;
        // Offset
        offset[k] = Beta[row * nB + k];
        row++;

        // Linear
        for (int i = 0; i < nA; i++) {
            // Beta has coeff for A_i
            // Store at deriv1[i, k]
            deriv1[i * nB + k] = Beta[row * nB + k];
            row++;
        }

        // Quadratic
        for (int i = 0; i < nA; i++) {
            for (int j = i; j < nA; j++) {
                double coeff = Beta[row * nB + k];
                double val = (i == j) ? 2.0 * coeff : coeff;

                // Store in deriv2[i, j, k] and [j, i, k]
                // Index: (i*nA + j)*nB + k
                deriv2[(i * nA + j) * nB + k] = val;
                deriv2[(j * nA + i) * nB + k] = val;

                row++;
            }
        }
    }

    // Compute Covariance
    // H = (D^T D)^-1
    double *DtD = (double *)calloc(M * M, sizeof(double));
    // D_copy is T x M. DtD = D^T * D
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                M, M, T, 1.0, D_copy, M, D_copy, M, 0.0, DtD, M);

    // Invert DtD -> H
    // Using dpotrf/dpotri (Cholesky) if positive definite, or dgetrf/dgetri (LU).
    // DtD should be symmetric positive definite if D has full rank.
    info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', M, DtD, M);
    if (info == 0) {
        info = LAPACKE_dpotri(LAPACK_ROW_MAJOR, 'U', M, DtD, M);
        // Fill lower triangle
        for(int i=0; i<M; i++) for(int j=i+1; j<M; j++) DtD[j*M+i] = DtD[i*M+j];
    } else {
        fprintf(stderr, "DtD not PD, trying LU\n");
        // Recompute DtD
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                M, M, T, 1.0, D_copy, M, D_copy, M, 0.0, DtD, M);
        int *ipiv = (int *)malloc(M * sizeof(int));
        LAPACKE_dgetrf(LAPACK_ROW_MAJOR, M, M, DtD, M, ipiv);
        LAPACKE_dgetri(LAPACK_ROW_MAJOR, M, DtD, M, ipiv);
        free(ipiv);
    }
    double *H = DtD; // Alias

    // Initialize Total Covariance with contribution from B
    // Sigma_total = Sigma_B (x) H
    int dim_cov = M * nB;
    double *cov_out = (double *)calloc(dim_cov * dim_cov, sizeof(double));

    // Term B: Block (k, l) = Sigma_B[k,l] * H
    for (int k = 0; k < nB; k++) {
        for (int l = 0; l < nB; l++) {
            double sig = pcaB->cov_pca[k * nB + l];
            // Copy sig * H to block
            for (int r = 0; r < M; r++) {
                for (int c = 0; c < M; c++) {
                    int R = k * M + r; // We group parameters by output index k
                    int C = l * M + c; // Or group by parameter index? Standard vec(Beta) groups by col of Beta.
                    // vec(Beta) = [Beta_0^T, Beta_1^T, ...]^T where Beta_k is k-th column.
                    // So first M elements are parameters for 1st output.
                    cov_out[R * dim_cov + C] = sig * H[r * M + c];
                }
            }
        }
    }

    // Term A: Add contribution from Sigma_A
    // Loop over time t
    double *J_t = (double *)malloc(M * nA * sizeof(double)); // Jacobian of D_t w.r.t A
    double *Q_t = (double *)malloc(M * M * sizeof(double)); // J * Sigma_A * J^T
    double *temp_MA = (double *)malloc(M * nA * sizeof(double));

    // Precompute H * D_t^T for all t?
    // Let's compute iteratively.
    // For each t, compute contribution to Cov(Beta).
    // Contrib_t = H * (D_t^T D_t) * Cov(w_t) * H? No.
    // It is simpler:
    // Cov(Beta) += H * [Sum_t (D_t^T D_t) * Cov(u_t)] * H
    // where u_t is noise vector (size nB) due to A.
    // Cov(u_t)[k, l] = Beta_k^T * Q_t * Beta_l.

    // Wait, let's verify dimensions.
    // The term was H * D^T * (noise from A) ...
    // The noise term in d(Beta) is - H * sum_t ( D_t^T * dD_t * Beta )
    // = - H * sum_t ( D_t^T * (dD_t * Beta) ).
    // Let v_t = dD_t * Beta (vector size nB). v_t[k] = dD_t . Beta_k
    // Total error = - H * sum_t ( D_t^T (outer) v_t^T ) ?
    // Vectorized error d(vec(Beta)).
    // d(Beta_k) = - H * sum_t ( D_t^T * v_t[k] ).
    // Cov(Beta_k, Beta_l) = H * sum_t sum_s [ D_t^T * Cov(v_t[k], v_s[l]) * D_s ] * H.
    // Assuming independence between t and s:
    // = H * sum_t [ D_t^T * Cov(v_t[k], v_t[l]) * D_t ] * H.
    // Cov(v_t[k], v_t[l]) = Beta_k^T * Cov(dD_t^T) * Beta_l?
    // dD_t is 1 x M (row). Transpose is M x 1.
    // v_t[k] = dD_t * Beta_k = Beta_k^T * dD_t^T.
    // Cov = Beta_k^T * Cov(dD_t^T) * Beta_l.
    // Cov(dD_t^T) is M x M matrix Q_t.
    // So scalar s_{t,kl} = Beta_k^T * Q_t * Beta_l.
    // Contribution matrix C_{kl} = H * [ sum_t s_{t,kl} * (D_t^T D_t) ] * H.

    double *termA = (double *)calloc(dim_cov * dim_cov, sizeof(double));

    // We need Beta columns (M x 1)
    double **Beta_cols = (double **)malloc(nB * sizeof(double*));
    for(int k=0; k<nB; k++) {
        Beta_cols[k] = (double*)malloc(M * sizeof(double));
        for(int m=0; m<M; m++) Beta_cols[k][m] = Beta[m * nB + k];
    }

    // Workspace for sum term
    double *Sum_Mt = (double *)calloc(M * M * nB * nB, sizeof(double));
    // We store sum_t s_{t,kl} * (D_t^T D_t) for each k,l pair.

    for (int t = 0; t < T; t++) {
        // 1. Construct J_t (M x nA)
        memset(J_t, 0, M * nA * sizeof(double));
        // Linear part (rows 1..nA)
        for(int i=0; i<nA; i++) J_t[(1+i)*nA + i] = 1.0;

        // Quadratic part
        int row = 1 + nA;
        double *scores = &pcaA->scores[t * nA];
        for (int i = 0; i < nA; i++) {
            for (int j = i; j < nA; j++) {
                // Term x_i x_j
                // deriv wrt x_k
                // if k=i: x_j. if k=j: x_i.
                // J_t[row, i] += scores[j]
                J_t[row * nA + i] += scores[j];
                // J_t[row, j] += scores[i]
                J_t[row * nA + j] += scores[i];
                row++;
            }
        }

        // 2. Compute Q_t = J_t * Sigma_A * J_t^T
        // Sigma_A is pcaA->cov_pca (nA x nA)
        // temp = J_t * Sigma_A
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    M, nA, nA, 1.0, J_t, nA, pcaA->cov_pca, nA, 0.0, temp_MA, nA);
        // Q_t = temp * J_t^T
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    M, M, nA, 1.0, temp_MA, nA, J_t, nA, 0.0, Q_t, M);

        // 3. Compute M_t = D_t^T * D_t (M x M)
        // D_t is row t of D_copy
        double *Dt = &D_copy[t * M];
        // This is rank 1. M_t[i,j] = Dt[i]*Dt[j].

        // 4. Update sums
        for (int k = 0; k < nB; k++) {
            for (int l = 0; l < nB; l++) {
                // s = Beta_k^T * Q_t * Beta_l
                double s = 0.0;
                // temp_vec = Q_t * Beta_l
                // s = Beta_k . temp_vec
                // Optimize:
                for(int r=0; r<M; r++) {
                    double tmp = 0;
                    for(int c=0; c<M; c++) tmp += Q_t[r*M+c] * Beta_cols[l][c];
                    s += Beta_cols[k][r] * tmp;
                }

                // Add s * M_t to Sum_Mt block (k,l)
                // block index: (k * nB + l) * (M*M)
                double *block = &Sum_Mt[(k * nB + l) * M * M];
                for(int r=0; r<M; r++) {
                    for(int c=0; c<M; c++) {
                        block[r*M+c] += s * Dt[r] * Dt[c];
                    }
                }
            }
        }
    }

    // Finalize term A
    // For each block (k,l): C_{kl}^A = H * Sum_Mt[k,l] * H
    double *temp_MM = (double *)malloc(M * M * sizeof(double));
    for (int k = 0; k < nB; k++) {
        for (int l = 0; l < nB; l++) {
            double *sum_block = &Sum_Mt[(k * nB + l) * M * M];
            // temp = H * sum_block
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        M, M, M, 1.0, H, M, sum_block, M, 0.0, temp_MM, M);
            // res = temp * H
            // Store in cov_out block
            // We need a temp storage or write directly?
            // cov_out is huge (MnB x MnB). We access block (k,l).
            // But we need to ADD to existing cov_out.
            // Let's compute to a small buffer then add.
             double *res_block = (double *)malloc(M * M * sizeof(double));
             cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        M, M, M, 1.0, temp_MM, M, H, M, 0.0, res_block, M);

             for(int r=0; r<M; r++) {
                 for(int c=0; c<M; c++) {
                     int R = k * M + r;
                     int C = l * M + c;
                     cov_out[R * dim_cov + C] += res_block[r*M + c];
                 }
             }
             free(res_block);
        }
    }

    // Save results
    long dims_offset[] = {nB};
    write_fits("output_offset.fits", offset, 1, dims_offset);

    long dims_deriv1[] = {nB, nA}; // FITS standard: (nA, nB) in C (slowest to fastest) or (nB, nA)?
    // FITS images are FORTRAN order (x, y, z).
    // If I want "dimension nA x nB", and I have C array [nA][nB] (row major),
    // FITS will see it as NAXIS1=nB, NAXIS2=nA.
    // If user wants NAXIS1=nA, NAXIS2=nB?
    // "dimension nA x nB" usually means matrix size.
    // I will write it as is.
    write_fits("output_deriv1.fits", deriv1, 2, dims_deriv1);

    long dims_deriv2[] = {nB, nA, nA};
    write_fits("output_deriv2.fits", deriv2, 3, dims_deriv2);

    long dims_cov[] = {dim_cov, dim_cov};
    write_fits("output_cov.fits", cov_out, 2, dims_cov);

    printf("Results saved.\n");

    // Cleanup
    free(D);
    free(D_copy);
    free(Y);
    free(offset);
    free(deriv1);
    free(deriv2);
    free(DtD);
    free(cov_out);
    free(J_t);
    free(Q_t);
    free(temp_MA);
    free(Sum_Mt);
    free(temp_MM);
    free(termA);
    for(int k=0; k<nB; k++) free(Beta_cols[k]);
    free(Beta_cols);
}

void free_pca(PCA_Result *p) {
    if (p->scores) free(p->scores);
    if (p->components) free(p->components);
    if (p->mean) free(p->mean);
    if (p->cov_pca) free(p->cov_pca);
}

int main(int argc, char *argv[]) {
    if (argc < 3) {
        // fprintf(stderr, "Usage: %s nA nB\n", argv[0]);
    }

    int nA = (argc >= 2) ? atoi(argv[1]) : 3;
    int nB = (argc >= 3) ? atoi(argv[2]) : 2;

    Dataset dataA, dataB, covA, covB;

    read_fits("dataA.fits", &dataA);
    read_fits("dataB.fits", &dataB);
    read_fits("covA.fits", &covA);
    read_fits("covB.fits", &covB);

    PCA_Result pcaA, pcaB;
    perform_pca(&dataA, nA, &pcaA);
    perform_pca(&dataB, nB, &pcaB);

    propagate_covariance(&covA, &pcaA);
    propagate_covariance(&covB, &pcaB);

    fit_quadratic(&pcaA, &pcaB);

    free_dataset(&dataA);
    free_dataset(&dataB);
    free_pca(&pcaA);
    free_pca(&pcaB);
    free_dataset(&covA);
    free_dataset(&covB);

    return 0;
}
