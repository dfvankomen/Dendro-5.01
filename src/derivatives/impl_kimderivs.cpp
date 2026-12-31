#include "derivatives/impl_kimderivs.h"

#include "derivatives/derivs_compact.h"
#include "refel.h"

#include <stdexcept>

namespace dendroderivs {

MatrixDiagonalEntries* createKimDiagonals() {
    // NOTE: this is standard stencil, not updated, this is **INCORRECT** but
    // left here for previous versions for now

    // const double alpha   = 0.5;
    // const double beta    = 1.0 / 20.0;
    //
    // const double a1      = 17.0 / 24.0;
    // const double a2      = 101.0 / 600.0;
    // const double a3      = 1.0 / 600.0;

    // these are the correct alpha, beta, a1, a2, a3
    const double alpha   = 0.5862704032801503;
    const double beta    = 9.549533555017055e-2;

    const double a1      = 0.6431406736919156;
    const double a2      = 0.2586011023495066;
    const double a3      = 7.140953479797375e-3;

    // i = 0
    const double alpha01 = 43.65980335321481;
    const double beta02  = 92.40143116322876;

    const double b01     = -86.92242000231872;
    const double b02     = 47.58661913475775;
    const double b03     = 57.30693626084370;
    const double b04     = -13.71254216556246;
    const double b05     = 2.659826729790792;
    const double b06     = -0.2598929200600359;

    // i = 1
    const double alpha10 = 0.08351537442980239;
    const double alpha12 = 1.961483362670730;
    const double beta13  = 0.8789761422182460;

    const double b10     = -0.3199960780333493;
    const double b12     = 0.07735499170041915;
    const double b13     = 1.496612372811008;
    const double b14     = 0.2046919801608821;
    const double b15     = -0.02229717539815850;
    const double b16     = 0.001702365014746567;

    // i = 2
    const double beta20  = 0.008073091519768687;
    const double alpha21 = 0.2162434143850924;
    const double alpha23 = 1.052242062502679;
    const double beta24  = 0.2116022463346598;

    const double b20     = -0.03644974757120792;
    const double b21     = -0.4997030280694729;
    const double b23     = 0.7439822445654316;
    const double b24     = 0.5629384925762924;
    const double b25     = 0.01563884275691290;
    const double b26     = -0.0003043666146108995;

    const double b00     = -(b01 + b02 + b03 + b04 + b05 + b06);
    const double b11     = -(b10 + b12 + b13 + b14 + b15 + b16);
    const double b22     = -(b20 + b21 + b23 + b24 + b25 + b26);

    // boundary elements for P matrix for 1st derivative
    std::vector<std::vector<double>> P1DiagBoundary{
        {1.0, alpha01, beta02},
        {alpha10, 1.0, alpha12, beta13},
        {beta20, alpha21, 1.0, alpha23, beta24}};
    // diagonal elements for P matrix for 1st derivative
    std::vector<double> P1DiagInterior{beta, alpha, 1.0, alpha, beta};
    // boundary elements for Q matrix for 1st derivative
    std::vector<std::vector<double>> Q1DiagBoundary{
        {b00, b01, b02, b03, b04, b05, b06},
        {b10, b11, b12, b13, b14, b15, b16},
        {b20, b21, b22, b23, b24, b25, b26},
    };
    // diagonal elements for Q matrix for 1st derivative
    std::vector<double> Q1DiagInterior{-a3, -a2, -a1, 0.0, a1, a2, a3};
    // boundary elements for P matrix for 2nd derivative
    std::vector<std::vector<double>> P2DiagBoundary{
        {1.0, 0.0, 0.0},
    };
    // diagonal elements for P matrix for 2nd derivative
    std::vector<double> P2DiagInterior{0.0, 1.0, 0.0};
    // boundary elements for Q matrix for 2nd derivative
    std::vector<std::vector<double>> Q2DiagBoundary{{1.0, 0.0}};
    std::vector<double> Q2DiagInterior{0.0, 1.0, 0.0};

    // store the entries for matrix creation
    MatrixDiagonalEntries* diagEntries = new MatrixDiagonalEntries{
        P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary};

    return diagEntries;
}
MatrixDiagonalEntries* createKim07Diagonals() {
    // NOTE: this is standard stencil, not updated, this is **INCORRECT** but
    // left here for previous versions for now

    // const double alpha   = 0.5;
    // const double beta    = 1.0 / 20.0;
    //
    // const double a1      = 17.0 / 24.0;
    // const double a2      = 101.0 / 600.0;
    // const double a3      = 1.0 / 600.0;

    // these are the correct alpha, beta, a1, a2, a3
    const double alpha   = 0.5862704032801503;
    const double beta    = 9.549533555017055e-2;

    const double a1      = 0.6431406736919156;
    const double a2      = 0.2586011023495066;
    const double a3      = 7.140953479797375e-3;

    // CITE: Kim, J. Comput. Phys. 225 (2007) 995, Table 5
    // Gamma Coefficients
    const double gamma01 = 5.912678614078549;
    const double gamma02 = 3.775623951744012;

    const double gamma10 = 0.08360703307833438;
    const double gamma12 = 2.058102869495757;

    const double gamma20 = 0.03250008295108466;
    const double gamma21 = 0.3998040493524358;

    const double gamma13 = 0.9704052014790193;
    const double gamma23 = 0.7719261277615860;

    const double gamma24 = 0.1626635931256900;

    // b Coefficients
    const double b01 = -3.456878182643609;
    const double b02 = 5.839043358834730;

    const double b10 = -0.3177447290722621;
    const double b12 = -0.02807631929593225;

    const double b20 = -0.1219006056449124;
    const double b21 = -0.6301651351188667;

    const double b03 = 1.015886726041007;
    const double b13 = 1.593461635747659;
    const double b23 = 0.6521195063966084;

    const double b04 = -0.2246526470654333;
    // NOTE: b14 used to read 0.2533207..., two digits swapped against Table 5
    const double b14 = 0.2533027046976367;
    const double b24 = 0.3938843551210350;

    const double b05 = 0.08564940889936562;
    const double b15 = -0.03619652460174756;
    const double b25 = 0.01904944407973912;

    const double b06 = -0.01836710059356763;
    const double b16 = 0.004080281419108407;
    const double b26 = -0.001027260523947668;

    const double b00     = -(b01 + b02 + b03 + b04 + b05 + b06);
    const double b11     = -(b10 + b12 + b13 + b14 + b15 + b16);
    const double b22     = -(b20 + b21 + b23 + b24 + b25 + b26);

    // boundary elements for P matrix for 1st derivative
    std::vector<std::vector<double>> P1DiagBoundary{
        {1.0, gamma01, gamma02},
        {gamma10, 1.0, gamma12, gamma13},
        {gamma20, gamma21, 1.0, gamma23, gamma24}};
    // diagonal elements for P matrix for 1st derivative
    std::vector<double> P1DiagInterior{beta, alpha, 1.0, alpha, beta};
    // boundary elements for Q matrix for 1st derivative
    std::vector<std::vector<double>> Q1DiagBoundary{
        {b00, b01, b02, b03, b04, b05, b06},
        {b10, b11, b12, b13, b14, b15, b16},
        {b20, b21, b22, b23, b24, b25, b26},
    };
    // diagonal elements for Q matrix for 1st derivative
    std::vector<double> Q1DiagInterior{-a3, -a2, -a1, 0.0, a1, a2, a3};
    // boundary elements for P matrix for 2nd derivative
    std::vector<std::vector<double>> P2DiagBoundary{
        {1.0, 0.0, 0.0},
    };
    // diagonal elements for P matrix for 2nd derivative
    std::vector<double> P2DiagInterior{0.0, 1.0, 0.0};
    // boundary elements for Q matrix for 2nd derivative
    std::vector<std::vector<double>> Q2DiagBoundary{{1.0, 0.0}};
    std::vector<double> Q2DiagInterior{0.0, 1.0, 0.0};

    // store the entries for matrix creation
    MatrixDiagonalEntries* diagEntries = new MatrixDiagonalEntries{
        P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary};

    return diagEntries;
}
MatrixDiagonalEntries* createKim16Diagonals() {
    // NOTE: this is standard stencil, not updated, this is **INCORRECT** but
    // left here for previous versions for now

    // const double alpha   = 0.5;
    // const double beta    = 1.0 / 20.0;
    //
    // const double a1      = 17.0 / 24.0;
    // const double a2      = 101.0 / 600.0;
    // const double a3      = 1.0 / 600.0;

    // these are the correct alpha, beta, a1, a2, a3
    const double alpha   = 0.5862704032801503;
    const double beta    = 9.549533555017055e-2;

    const double a1      = 0.6431406736919156;
    const double a2      = 0.2586011023495066;
    const double a3      = 7.140953479797375e-3;

    // NOTE: the wall rows below are not consistent, 15 entries differ from kim.h;
    // kept so that earlier KIM416 runs reproduce, KIM416_KIMH has corrected rows
    // Gamma Coefficients
const double gamma01 = 9.2793108237360826;
const double gamma02 = 9.8711877434133051;

const double gamma10 = 0.11737546726594537;
const double gamma12 = 0.92985849448052303;

const double gamma20 = -0.067747720334188354;
const double gamma21 = -0.1945053944676567;

const double gamma13 = -0.067839996199150834;
const double gamma23 = 1.279653347145571;

const double gamma24 = 0.208243248769505742;

// b Coefficients

const double b01 = -9.9196421679170452;
const double b02 = 10.088151775649886;

const double b10 = -0.4197688256685424;

const double b12 = 1.1593253854830003;

const double b20 = -0.36722447739446801;
const double b21 = -0.20875339530974462;

const double b03 = 4.1769640418803286;
const double b13 = 0.31685779023808876;
const double b23 = 0.9891760218458036;

const double b04 = -0.82222300519220712;
const double b14 = -0.096453054902842381;
const double b24 = 0.63518699715000262;

const double b05 = 0.14757709267988142;
const double b15 = 0.015579947274307879;
const double b25 = 0.002145463566246068;

const double b06 = -0.014332365879513103;
const double b16 = -0.001455364158464077;
const double b26 = 0.0010119119030585999;

    const double b00     = -(b01 + b02 + b03 + b04 + b05 + b06);
    const double b11     = -(b10 + b12 + b13 + b14 + b15 + b16);
    const double b22     = -(b20 + b21 + b23 + b24 + b25 + b26);

    // boundary elements for P matrix for 1st derivative
    std::vector<std::vector<double>> P1DiagBoundary{
        {1.0, gamma01, gamma02},
        {gamma10, 1.0, gamma12, gamma13},
        {gamma20, gamma21, 1.0, gamma23, gamma24}};
    // diagonal elements for P matrix for 1st derivative
    std::vector<double> P1DiagInterior{beta, alpha, 1.0, alpha, beta};
    // boundary elements for Q matrix for 1st derivative
    std::vector<std::vector<double>> Q1DiagBoundary{
        {b00, b01, b02, b03, b04, b05, b06},
        {b10, b11, b12, b13, b14, b15, b16},
        {b20, b21, b22, b23, b24, b25, b26},
    };
    // diagonal elements for Q matrix for 1st derivative
    std::vector<double> Q1DiagInterior{-a3, -a2, -a1, 0.0, a1, a2, a3};
    // boundary elements for P matrix for 2nd derivative
    std::vector<std::vector<double>> P2DiagBoundary{
        {1.0, 0.0, 0.0},
    };
    // diagonal elements for P matrix for 2nd derivative
    std::vector<double> P2DiagInterior{0.0, 1.0, 0.0};
    // boundary elements for Q matrix for 2nd derivative
    std::vector<std::vector<double>> Q2DiagBoundary{{1.0, 0.0}};
    std::vector<double> Q2DiagInterior{0.0, 1.0, 0.0};

    // store the entries for matrix creation
    MatrixDiagonalEntries* diagEntries = new MatrixDiagonalEntries{
        P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary};

    return diagEntries;
} 

// KIM416 with the wall rows of the BYU group's unpublished kim.h, which differ in
// 15 entries and are exact to 4th order; not checked against a published table
MatrixDiagonalEntries* createKim16KimhDiagonals() {
    const double alpha = 0.5862704032801503;
    const double beta = 0.09549533555017055;

    const double a1 = 0.6431406736919156;
    const double a2 = 0.2586011023495066;
    const double a3 = 0.007140953479797375;

    const double gamma01 = 9.279310823736082;
    const double gamma02 = 9.8711877434133051;
    const double gamma10 = 0.11737546726594537;
    const double gamma12 = 0.92895849448052303;
    const double gamma13 = -0.067839996199150834;
    const double gamma20 = -0.067477420334188354;
    const double gamma21 = -0.1945509344676567;
    const double gamma23 = 1.279565347145571;
    const double gamma24 = 0.20842348769505742;

    const double b01 = -9.9196421679170452;
    const double b02 = 10.088151775649886;
    const double b03 = 4.1769460418803268;
    const double b04 = -0.82222305192207212;
    const double b05 = 0.14757709267988142;
    const double b06 = -0.014332365879513103;

    const double b10 = -0.4197688256685424;
    const double b12 = 1.1593253854830003;
    const double b13 = 0.31685797023808876;
    const double b14 = -0.096453054902842381;
    const double b15 = 0.015579947274307879;
    const double b16 = -0.0014553614585464077;

    const double b20 = 0.20875393530974462;
    const double b21 = -0.36722447739446801;
    const double b23 = 0.98917602108458036;
    const double b24 = 0.63518969715000262;
    const double b25 = 0.0042145635666246068;
    const double b26 = 0.0010111910030585999;

    const double b00 = -(b01 + b02 + b03 + b04 + b05 + b06);
    const double b11 = -(b10 + b12 + b13 + b14 + b15 + b16);
    const double b22 = -(b20 + b21 + b23 + b24 + b25 + b26);

    std::vector<std::vector<double>> P1DiagBoundary{
        {1.0, gamma01, gamma02},
        {gamma10, 1.0, gamma12, gamma13},
        {gamma20, gamma21, 1.0, gamma23, gamma24}};
    std::vector<double> P1DiagInterior{beta, alpha, 1.0, alpha, beta};
    std::vector<std::vector<double>> Q1DiagBoundary{
        {b00, b01, b02, b03, b04, b05, b06},
        {b10, b11, b12, b13, b14, b15, b16},
        {b20, b21, b22, b23, b24, b25, b26},
    };
    std::vector<double> Q1DiagInterior{-a3, -a2, -a1, 0.0, a1, a2, a3};

    return new MatrixDiagonalEntries{P1DiagInterior, P1DiagBoundary,
                                     Q1DiagInterior, Q1DiagBoundary};
}

MatrixDiagonalEntries* createBYU_KIM_1_Diagonals() {
		double alpha0 = 0.5770460201292381;
		double alpha = alpha0 ;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 9.820500840908007;
		double gamma02 = 10.282867796276006;
		double gamma10 = 0.08185064221837997;
		double gamma12 = 1.68906274817202;
		double gamma13 = 0.496147893139263;
		double gamma20 = 0.015218619469010378;
		double gamma21 = 0.313606951149977;
		double gamma23 = 0.7939030813731411;
		double gamma24 = 0.14913730019362592;
		double a00 =  - 3.7344525106358377;
		double a01 =  - 10.765902293945098;
		double a02 = 11.158777464424904;
		double a03 = 3.8932795799678406;
		double a04 =  - 0.6389839716987255;
		double a05 = 0.09587727382044378;
		double a06 =  - 0.008595531659208112;
		double a10 =  - 0.31850909623408924;
		double a11 =  - 1.396944235857124;
		double a12 = 0.536401605870878;
		double a13 = 1.122316892896269;
		double a14 = 0.05945060450387947;
		double a15 =  - 0.0027438380250889333;
		double a16 = 0.000028066844770735025;
		double a20 =  - 0.06702204160713257;
		double a21 =  - 0.6115799835980097;
		double a22 =  - 0.4353270505424934;
		double a23 = 0.7147300302515313;
		double a24 = 0.3855053316097469;
		double a25 = 0.014273663642987601;
		double a26 =  - 0.0005799497566284084;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
MatrixDiagonalEntries* createBYU_KIM_2_Diagonals() {
		double alpha0 = 0.5770460201292381;
		double alpha = alpha0;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 9.82050086297005;
		double gamma02 = 10.282867809058313;
		double gamma10 = 0.08185064221829087;
		double gamma12 = 1.6890627481714804;
		double gamma13 = 0.4961478931388701;
		double gamma20 = 0.017918887158094664;
		double gamma21 = 0.33500390219730425;
		double gamma23 = 0.7548768581531722;
		double gamma24 = 0.13667343083285768;
		double a00 =  - 3.73445251380582;
		double a01 =  - 10.765902315893966;
		double a02 = 11.158777481815811;
		double a03 = 3.8932795799881186;
		double a04 =  - 0.6389839738157034;
		double a05 = 0.09587727397420936;
		double a06 =  - 0.008595531676508965;
		double a10 =  - 0.31850909623427476;
		double a11 =  - 1.396944235854646;
		double a12 = 0.5364016058704685;
		double a13 = 1.1223168928950014;
		double a14 = 0.059450604503400145;
		double a15 =  - 0.0027438380250710795;
		double a16 = 0.00002806684476978311;
		double a20 =  - 0.07670359108573083;
		double a21 =  - 0.6273443641711278;
		double a22 =  - 0.37833992259630045;
		double a23 = 0.7128462614236629;
		double a24 = 0.3572245284141374;
		double a25 = 0.012842138314361781;
		double a26 =  - 0.0005250502990408262;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
MatrixDiagonalEntries* createBYU_KIM_3_Diagonals() {
		double alpha0 = 0.5770460201292381;
		double alpha = alpha0;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 7.382379779615977;
		double gamma02 = 6.118391304628355;
		double gamma10 = 0.0643250419496078;
		double gamma12 = 2.2530485889042495;
		double gamma13 = 0.8947355749693718;
		double gamma20 = 0.014504838045567564;
		double gamma21 = 0.2617273578999557;
		double gamma23 = 1.1103024822053873;
		double gamma24 = 0.3070536064807722;
		double a00 =  - 3.438756041105928;
		double a01 =  - 6.120972374525143;
		double a02 = 7.819283685619206;
		double a03 = 2.0327058980757524;
		double a04 =  - 0.3578340204185375;
		double a05 = 0.07704263923912963;
		double a06 =  - 0.011469786857738811;
		double a10 =  - 0.26336891217791125;
		double a11 =  - 1.6681586712175933;
		double a12 = 0.04049340369078189;
		double a13 = 1.7567567175439678;
		double a14 = 0.142593090701886;
		double a15 =  - 0.00853232551642941;
		double a16 = 0.0002166969599412292;
		double a20 =  - 0.058823348930526466;
		double a21 =  - 0.5249167357886829;
		double a22 =  - 0.7144983957840794;
		double a23 = 0.5832981939848182;
		double a24 = 0.6747270495592943;
		double a25 = 0.04258038995809657;
		double a26 =  - 0.0023671529988773224;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
    
MatrixDiagonalEntries* createBYU_KIM_4_Diagonals() {
		double alpha0 = 0.5770460201292381;
		double alpha = alpha0 ;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 9.092199664350433;
		double gamma02 = 10.362304786419537;
		double gamma10 = 0.10511747198457709;
		double gamma12 = 1.3999606300191687;
		double gamma13 = 0.36626783281004827;
		double gamma20 = 0.010832502509735786;
		double gamma21 = 0.23818680686599208;
		double gamma23 = 1.1282790769923212;
		double gamma24 = 0.28864969919854105;
		double a00 =  - 3.583310087673525;
		double a01 =  - 9.995923639727009;
		double a02 = 9.549519843633083;
		double a03 = 4.968473573688743;
		double a04 =  - 1.17661765410291;
		double a05 = 0.2747094330971768;
		double a06 =  - 0.03685144021286404;
		double a10 =  - 0.380753971849515;
		double a11 =  - 1.1730254249425538;
		double a12 = 0.6536944559326225;
		double a13 = 0.8627866179739128;
		double a14 = 0.03735935464342531;
		double a15 = 0.0004486340570757499;
		double a16 =  - 0.0005096658149371253;
		double a20 =  - 0.04678686551681484;
		double a21 =  - 0.5104482821604837;
		double a22 =  - 0.770033072247565;
		double a23 = 0.6228933619764672;
		double a24 = 0.67271251593522;
		double a25 = 0.033041689527390984;
		double a26 =  - 0.001379347514430855;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
MatrixDiagonalEntries* createBYU_KIM_5_Diagonals() {
		double alpha0 = 0.5770460201292381;
		double alpha = alpha0;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 9.82050086297005;
		double gamma02 = 10.282867809058313;
		double gamma10 = 0.08185064221829087;
		double gamma12 = 1.6890627481714804;
		double gamma13 = 0.4961478931388701;
		double gamma20 = 0.010832502509737819;
		double gamma21 = 0.2381868068661776;
		double gamma23 = 1.128279076992181;
		double gamma24 = 0.28864969919845446;
		double a00 =  - 3.73445251380582;
		double a01 =  - 10.765902315893966;
		double a02 = 11.158777481815811;
		double a03 = 3.8932795799881186;
		double a04 =  - 0.6389839738157034;
		double a05 = 0.09587727397420936;
		double a06 =  - 0.008595531676508965;
		double a10 =  - 0.31850909623427476;
		double a11 =  - 1.396944235854646;
		double a12 = 0.5364016058704685;
		double a13 = 1.1223168928950014;
		double a14 = 0.059450604503400145;
		double a15 =  - 0.0027438380250710795;
		double a16 = 0.00002806684476978311;
		double a20 =  - 0.046786865516800155;
		double a21 =  - 0.5104482821608083;
		double a22 =  - 0.7700330722473107;
		double a23 = 0.6228933619765842;
		double a24 = 0.6727125159356983;
		double a25 = 0.033041689527405986;
		double a26 =  - 0.0013793475144312974;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
MatrixDiagonalEntries* createBYU_KIM_6_Diagonals() {
double alpha0 = 0.5770460201292381;
		double alpha = alpha0;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 9.82050086297005;
		double gamma02 = 10.282867809058313;
		double gamma10 = 0.36393960516685847;
		double gamma12 =  - 6.34581504273248;
		double gamma13 =  - 5.455121314714797;
		double gamma20 = 0.010832502509737819;
		double gamma21 = 0.2381868068661776;
		double gamma23 = 1.128279076992181;
		double gamma24 = 0.28864969919845446;
		double a00 =  - 3.73445251380582;
		double a01 =  - 10.765902315893966;
		double a02 = 11.158777481815811;
		double a03 = 3.8932795799881186;
		double a04 =  - 0.6389839738157034;
		double a05 = 0.09587727397420936;
		double a06 =  - 0.008595531676508965;
		double a10 =  - 1.1690129655580526;
		double a11 = 2.5693037088752675;
		double a12 = 7.670098232641336;
		double a13 =  - 7.8155049102691265;
		double a14 =  - 1.3854291627394484;
		double a15 = 0.1415361269516958;
		double a16 =  - 0.010991029895683714;
		double a20 =  - 0.046786865516800155;
		double a21 =  - 0.5104482821608083;
		double a22 =  - 0.7700330722473107;
		double a23 = 0.6228933619765842;
		double a24 = 0.6727125159356983;
		double a25 = 0.033041689527405986;
		double a26 =  - 0.0013793475144312974;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
MatrixDiagonalEntries* createBYU_KIM_7_Diagonals() {
double alpha0 = 0.5770460201292381;
		double alpha = alpha0;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 11.72056913137962;
		double gamma02 = 15.554462594162011;
		double gamma10 = 0.36393960516685847;
		double gamma12 =  - 6.34581504273248;
		double gamma13 =  - 5.455121314714797;
		double gamma20 = 0.010832502509737819;
		double gamma21 = 0.2381868068661776;
		double gamma23 = 1.128279076992181;
		double gamma24 = 0.28864969919845446;
		double a00 =  - 3.8692568733227635;
		double a01 =  - 15.341379957576446;
		double a02 = 12.883637219907088;
		double a03 = 7.717258726068238;
		double a04 =  - 1.6841269855708267;
		double a05 = 0.3293382198137049;
		double a06 =  - 0.03547034916968481;
		double a10 =  - 1.1690129655580526;
		double a11 = 2.5693037088752675;
		double a12 = 7.670098232641336;
		double a13 =  - 7.8155049102691265;
		double a14 =  - 1.3854291627394484;
		double a15 = 0.1415361269516958;
		double a16 =  - 0.010991029895683714;
		double a20 =  - 0.046786865516800155;
		double a21 =  - 0.5104482821608083;
		double a22 =  - 0.7700330722473107;
		double a23 = 0.6228933619765842;
		double a24 = 0.6727125159356983;
		double a25 = 0.033041689527405986;
		double a26 =  - 0.0013793475144312974;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
	MatrixDiagonalEntries* createBYU_KIM_8_Diagonals() {
		double alpha0 = 0.5770460201292381;
		double alpha = alpha0;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 10.124423686900291;
		double gamma02 = 13.061603846624669;
		double gamma10 = 0.36393960516397067;
		double gamma12 =  - 6.345815043464687;
		double gamma13 =  - 5.455121315585303;
		double gamma20 = 0.010832502509735786;
		double gamma21 = 0.23818680686599208;
		double gamma23 = 1.1282790769923212;
		double gamma24 = 0.28864969919854105;
		double a00 =  - 3.6694533066008543;
		double a01 =  - 12.369980002354707;
		double a02 = 10.464970745197672;
		double a03 = 6.987379266251513;
		double a04 =  - 1.7858832667253233;
		double a05 = 0.4303380766868438;
		double a06 =  - 0.05737147795252053;
		double a10 =  - 1.1690129655423311;
		double a11 = 2.569303709628177;
		double a12 = 7.6700982331484715;
		double a13 =  - 7.815504911034343;
		double a14 =  - 1.3854291629690247;
		double a15 = 0.14153612692248557;
		double a16 =  - 0.010991029895809476;
		double a20 =  - 0.04678686551681484;
		double a21 =  - 0.5104482821604837;
		double a22 =  - 0.770033072247565;
		double a23 = 0.6228933619764672;
		double a24 = 0.67271251593522;
		double a25 = 0.033041689527390984;
		double a26 =  - 0.001379347514430855;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
                std::vector<double> Q1DiagInterior{-a3, -a2, -a1, 0.0,
                                                   a1,  a2,  a3};

                // store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
	MatrixDiagonalEntries* createBYU_KIM_9_Diagonals() {
double alpha0 = 0.5770460201292381;
		double alpha = alpha0;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 9.092199640716895;
		double gamma02 = 10.362304769374216;
		double gamma10 = 0.36393960516685847;
		double gamma12 =  - 6.34581504273248;
		double gamma13 =  - 5.455121314714797;
		double gamma20 = 0.010832502509737819;
		double gamma21 = 0.2381868068661776;
		double gamma23 = 1.128279076992181;
		double gamma24 = 0.28864969919845446;
		double a00 =  - 3.583310083032476;
		double a01 =  - 9.995923596790389;
		double a02 = 9.549519902457892;
		double a03 = 4.968473477723128;
		double a04 =  - 1.1766177021837405;
		double a05 = 0.2747094406267014;
		double a06 =  - 0.03685144035384007;
		double a10 =  - 1.1690129655580526;
		double a11 = 2.5693037088752675;
		double a12 = 7.670098232641336;
		double a13 =  - 7.8155049102691265;
		double a14 =  - 1.3854291627394484;
		double a15 = 0.1415361269516958;
		double a16 =  - 0.010991029895683714;
		double a20 =  - 0.046786865516800155;
		double a21 =  - 0.5104482821608083;
		double a22 =  - 0.7700330722473107;
		double a23 = 0.6228933619765842;
		double a24 = 0.6727125159356983;
		double a25 = 0.033041689527405986;
		double a26 =  - 0.0013793475144312974;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
	MatrixDiagonalEntries* createBYU_KIM_10_Diagonals() {
double alpha0 = 0.5770460201292381;
		double alpha = alpha0;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 9.82050086297005;
		double gamma02 = 10.282867809058313;
		double gamma10 = 0.06432504195032081;
		double gamma12 = 2.253048588922067;
		double gamma13 = 0.8947355749649457;
		double gamma20 = 0.010832502509737819;
		double gamma21 = 0.2381868068661776;
		double gamma23 = 1.128279076992181;
		double gamma24 = 0.28864969919845446;
		double a00 =  - 3.73445251380582;
		double a01 =  - 10.765902315893966;
		double a02 = 11.158777481815811;
		double a03 = 3.8932795799881186;
		double a04 =  - 0.6389839738157034;
		double a05 = 0.09587727397420936;
		double a06 =  - 0.008595531676508965;
		double a10 =  - 0.2633689121814849;
		double a11 =  - 1.6681586712239223;
		double a12 = 0.040493403700274426;
		double a13 = 1.7567567175694963;
		double a14 = 0.14259309069789727;
		double a15 =  - 0.008532325517430831;
		double a16 = 0.00021669695996460306;
		double a20 =  - 0.046786865516800155;
		double a21 =  - 0.5104482821608083;
		double a22 =  - 0.7700330722473107;
		double a23 = 0.6228933619765842;
		double a24 = 0.6727125159356983;
		double a25 = 0.033041689527405986;
		double a26 =  - 0.0013793475144312974;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
	MatrixDiagonalEntries* createBYU_KIM_11_Diagonals() {
double alpha0 = 0.5770460201292381;
		double alpha = alpha0;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 7.382379779647204;
		double gamma02 = 6.118391304701528;
		double gamma10 = 0.10511747198457366;
		double gamma12 = 1.3999606300191616;
		double gamma13 = 0.36626783281006475;
		double gamma20 = 0.014504838045567564;
		double gamma21 = 0.2617273578999154;
		double gamma23 = 1.110302482205355;
		double gamma24 = 0.3070536064807964;
		double a00 =  - 3.4387560411379563;
		double a01 =  - 6.120972374567166;
		double a02 = 7.819283685673539;
		double a03 = 2.0327058980606223;
		double a04 =  - 0.3578340204155545;
		double a05 = 0.07704263923889951;
		double a06 =  - 0.011469786857726549;
		double a10 =  - 0.3807539718494947;
		double a11 =  - 1.1730254249425167;
		double a12 = 0.6536944559325863;
		double a13 = 0.8627866179738892;
		double a14 = 0.03735935464344308;
		double a15 = 0.0004486340570785038;
		double a16 =  - 0.0005096658149371573;
		double a20 =  - 0.058823348930518396;
		double a21 =  - 0.5249167357886487;
		double a22 =  - 0.714498395784144;
		double a23 = 0.5832981939847537;
		double a24 = 0.6747270495592782;
		double a25 = 0.0425803899581001;
		double a26 =  - 0.0023671529988773697;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
	 MatrixDiagonalEntries* createBYU_KIM_12_Diagonals() {
		double alpha0 = 0.5770460201292381;
		double alpha = alpha0;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 11.58496157030741;
		double gamma02 = 15.852448345394338;
		double gamma10 = 0.10511747198457709;
		double gamma12 = 1.3999606300191687;
		double gamma13 = 0.36626783281004827;
		double gamma20 = 0.015218619469010378;
		double gamma21 = 0.313606951149977;
		double gamma23 = 0.7939030813731411;
		double gamma24 = 0.14913730019362592;
		double a00 =  - 3.8476643371286463;
		double a01 =  - 15.182388400177983;
		double a02 = 11.824878603208575;
		double a03 = 8.313625081405567;
		double a04 =  - 1.3597705976146777;
		double a05 = 0.28263904140786467;
		double a06 =  - 0.031319390435685976;
		double a10 =  - 0.380753971849515;
		double a11 =  - 1.1730254249425538;
		double a12 = 0.6536944559326225;
		double a13 = 0.8627866179739128;
		double a14 = 0.03735935464342531;
		double a15 = 0.0004486340570757499;
		double a16 =  - 0.0005096658149371253;
		double a20 =  - 0.06702204160713257;
		double a21 =  - 0.6115799835980097;
		double a22 =  - 0.4353270505424934;
		double a23 = 0.7147300302515313;
		double a24 = 0.3855053316097469;
		double a25 = 0.014273663642987601;
		double a26 =  - 0.0005799497566284084;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
	MatrixDiagonalEntries* createBYU_KIM_13_Diagonals() {
double alpha0 = 0.5770460201292381;
		double alpha = alpha0;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 7.382379779647204;
		double gamma02 = 6.118391304701528;
		double gamma10 = 0.17427954622883998;
		double gamma12 = 0.16936101668592404;
		double gamma13 =  - 0.40635680897269083;
		double gamma20 = 0.014504838045567564;
		double gamma21 = 0.2617273578999154;
		double gamma23 = 1.110302482205355;
		double gamma24 = 0.3070536064807964;
		double a00 =  - 3.4387560411379563;
		double a01 =  - 6.120972374567166;
		double a02 = 7.819283685673539;
		double a03 = 2.0327058980606223;
		double a04 =  - 0.3578340204155545;
		double a05 = 0.07704263923889951;
		double a06 =  - 0.011469786857726549;
		double a10 =  - 0.5727257684097207;
		double a11 =  - 0.4112262980330496;
		double a12 = 1.4956215666978379;
		double a13 =  - 0.3873992442738074;
		double a14 =  - 0.14379120110929572;
		double a15 = 0.022496214935192167;
		double a16 =  - 0.002975269806106884;
		double a20 =  - 0.058823348930518396;
		double a21 =  - 0.5249167357886487;
		double a22 =  - 0.714498395784144;
		double a23 = 0.5832981939847537;
		double a24 = 0.6747270495592782;
		double a25 = 0.0425803899581001;
		double a26 =  - 0.0023671529988773697;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
	MatrixDiagonalEntries* createBYU_KIM_14_Diagonals() {
double alpha0 = 0.5770460201292381;
		double alpha = alpha0;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 11.72056913137962;
		double gamma02 = 15.554462594162011;
		double gamma10 = 0.1081072833783197;
		double gamma12 = 0.9879415284063021;
		double gamma13 =  - 0.01909104991398132;
		double gamma20 = 0.014504838045567564;
		double gamma21 = 0.2617273578999154;
		double gamma23 = 1.110302482205355;
		double gamma24 = 0.3070536064807964;
		double a00 =  - 3.8692568733227635;
		double a01 =  - 15.341379957576446;
		double a02 = 12.883637219907088;
		double a03 = 7.717258726068238;
		double a04 =  - 1.6841269855708267;
		double a05 = 0.3293382198137049;
		double a06 =  - 0.03547034916968481;
		double a10 =  - 0.3964964225581668;
		double a11 =  - 1.0420535476865542;
		double a12 = 1.1470798670311428;
		double a13 = 0.3494082667185844;
		double a14 =  - 0.06737997033390317;
		double a15 = 0.010504184268101917;
		double a16 =  - 0.0010623774454914835;
		double a20 =  - 0.058823348930518396;
		double a21 =  - 0.5249167357886487;
		double a22 =  - 0.714498395784144;
		double a23 = 0.5832981939847537;
		double a24 = 0.6747270495592782;
		double a25 = 0.0425803899581001;
		double a26 =  - 0.0023671529988773697;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
	MatrixDiagonalEntries* createBYU_KIM_15_Diagonals() {
double alpha0 = 0.5770460201292381;
		double alpha = alpha0;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 10.124421930341821;
		double gamma02 = 13.061601592420779;
		double gamma10 = 0.36393960516685847;
		double gamma12 =  - 6.34581504273248;
		double gamma13 =  - 5.455121314714797;
		double gamma20 = 0.014504838045567564;
		double gamma21 = 0.2617273578999154;
		double gamma23 = 1.110302482205355;
		double gamma24 = 0.3070536064807964;
		double a00 =  - 3.6694526780300785;
		double a01 =  - 12.36997789511369;
		double a02 = 10.464968940637677;
		double a03 = 6.9873780576381375;
		double a04 =  - 1.7858829589397163;
		double a05 = 0.4303380013201043;
		double a06 =  - 0.05737146796374551;
		double a10 =  - 1.1690129655580526;
		double a11 = 2.5693037088752675;
		double a12 = 7.670098232641336;
		double a13 =  - 7.8155049102691265;
		double a14 =  - 1.3854291627394484;
		double a15 = 0.1415361269516958;
		double a16 =  - 0.010991029895683714;
		double a20 =  - 0.058823348930518396;
		double a21 =  - 0.5249167357886487;
		double a22 =  - 0.714498395784144;
		double a23 = 0.5832981939847537;
		double a24 = 0.6747270495592782;
		double a25 = 0.0425803899581001;
		double a26 =  - 0.0023671529988773697;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
	MatrixDiagonalEntries* createBYU_KIM_16_Diagonals() {
double alpha0 = 0.5770460201292381;
		double alpha = alpha0;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 9.092199640716895;
		double gamma02 = 10.362304769374216;
		double gamma10 = 0.36393960516685847;
		double gamma12 =  - 6.34581504273248;
		double gamma13 =  - 5.455121314714797;
		double gamma20 = 0.014504838045567564;
		double gamma21 = 0.2617273578999154;
		double gamma23 = 1.110302482205355;
		double gamma24 = 0.3070536064807964;
		double a00 =  - 3.583310083032476;
		double a01 =  - 9.995923596790389;
		double a02 = 9.549519902457892;
		double a03 = 4.968473477723128;
		double a04 =  - 1.1766177021837405;
		double a05 = 0.2747094406267014;
		double a06 =  - 0.03685144035384007;
		double a10 =  - 1.1690129655580526;
		double a11 = 2.5693037088752675;
		double a12 = 7.670098232641336;
		double a13 =  - 7.8155049102691265;
		double a14 =  - 1.3854291627394484;
		double a15 = 0.1415361269516958;
		double a16 =  - 0.010991029895683714;
		double a20 =  - 0.058823348930518396;
		double a21 =  - 0.5249167357886487;
		double a22 =  - 0.714498395784144;
		double a23 = 0.5832981939847537;
		double a24 = 0.6747270495592782;
		double a25 = 0.0425803899581001;
		double a26 =  - 0.0023671529988773697;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}

MatrixDiagonalEntries* createBYU_KIM_17_Diagonals() {
		// the coefficients here were a copy of KIM_3; real ones are not available
		throw std::runtime_error("KIMBYU_17 is unavailable: its coefficients were a duplicate of KIMBYU_3");
	}

MatrixDiagonalEntries* createBYU_KIM_18_Diagonals() {
		double alpha0 = 0.5770460201292381;
		double alpha = alpha0;
		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 7.382379779647204;
		double gamma02 = 6.118391304701528;
		double gamma10 = 0.06106149690079044;
		double gamma12 = 2.6424801172618326;
		double gamma13 = 1.3710069602113883;
		double gamma20 = 0.014504838045567564;
		double gamma21 = 0.2617273578999154;
		double gamma23 = 1.110302482205355;
		double gamma24 = 0.3070536064807964;
		double a00 =  - 3.4387560411379563;
		double a01 =  - 6.120972374567166;
		double a02 = 7.819283685673539;
		double a03 = 2.0327058980606223;
		double a04 =  - 0.3578340204155545;
		double a05 = 0.07704263923889951;
		double a06 =  - 0.011469786857726549;
		double a10 =  - 0.25047387349211636;
		double a11 =  - 1.7715514547125182;
		double a12 =  - 0.5198462724609013;
		double a13 = 2.2536920432047496;
		double a14 = 0.318588110606521;
		double a15 =  - 0.0328153209921653;
		double a16 = 0.0024067678049133558;
		double a20 =  - 0.058823348930518396;
		double a21 =  - 0.5249167357886487;
		double a22 =  - 0.714498395784144;
		double a23 = 0.5832981939847537;
		double a24 = 0.6747270495592782;
		double a25 = 0.0425803899581001;
		double a26 =  - 0.0023671529988773697;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
MatrixDiagonalEntries* createBYU_KIM_19_Diagonals() {
double alpha0 = 0.5770460201292381;
		double alpha = alpha0;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 7.382379779647204;
		double gamma02 = 6.118391304701528;
		double gamma10 = 0.053558769421507044;
		double gamma12 = 2.843009383880429;
		double gamma13 = 1.6480384645594641;
		double gamma20 = 0.014504838045567564;
		double gamma21 = 0.2617273578999154;
		double gamma23 = 1.110302482205355;
		double gamma24 = 0.3070536064807964;
		double a00 =  - 3.4387560411379563;
		double a01 =  - 6.120972374567166;
		double a02 = 7.819283685673539;
		double a03 = 2.0327058980606223;
		double a04 =  - 0.3578340204155545;
		double a05 = 0.07704263923889951;
		double a06 =  - 0.011469786857726549;
		double a10 =  - 0.2311615287844447;
		double a11 =  - 1.8507243442530117;
		double a12 =  - 0.7937803097614184;
		double a13 = 2.470592586730826;
		double a14 = 0.46036823621123646;
		double a15 =  - 0.061408717577990914;
		double a16 = 0.006114077338592431;
		double a20 =  - 0.058823348930518396;
		double a21 =  - 0.5249167357886487;
		double a22 =  - 0.714498395784144;
		double a23 = 0.5832981939847537;
		double a24 = 0.6747270495592782;
		double a25 = 0.0425803899581001;
		double a26 =  - 0.0023671529988773697;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
	MatrixDiagonalEntries* createC6_1_Diagonals() {
		double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 =  - 3.531337876522152;
		double gamma02 =  - 11.2970068147929;
		double gamma10 = 0.16123050668544858;
		double gamma12 = 0.4741493035858441;
		double gamma13 =  - 0.038978437534430796;
		double a00 =  - 2.1419160987708987;
		double a01 = 14.474119440299228;
		double a02 =  - 8.297006814789217;
		double a03 =  - 4.4323356049301275;
		double a04 = 0.397139078188711;
		double a10 =  - 0.5431362438346228;
		double a11 =  - 0.5240000610825333;
		double a12 = 1.0747761362453676;
		double a13 =  - 0.0014084866408688862;
		double a14 =  - 0.006231344687109832;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}

		MatrixDiagonalEntries* createC6_2_Diagonals() {
		double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 = 6.201994599227448;
		double gamma02 = 3.3029918988489784;
		double gamma10 = 0.16123050668544858;
		double gamma12 = 0.4741493035858441;
		double gamma13 =  - 0.038978437534430796;
		double a00 =  - 3.3585826582465446;
		double a01 =  - 3.3703234318680804;
		double a02 = 6.302991898799598;
		double a03 = 0.4343306329296043;
		double a04 =  - 0.008416441632335094;
		double a10 =  - 0.5431362438346228;
		double a11 =  - 0.5240000610825333;
		double a12 = 1.0747761362453676;
		double a13 =  - 0.0014084866408688862;
		double a14 =  - 0.006231344687109832;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}

		MatrixDiagonalEntries* createC6_3_Diagonals() {
	double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 =  - 5.709369989147757;
		double gamma02 =  - 14.564054983960053;
		double gamma10 = 0.16123050668544858;
		double gamma12 = 0.4741493035858441;
		double gamma13 =  - 0.038978437534430796;
		double a00 =  - 1.8696620844451162;
		double a01 = 18.467178312134738;
		double a02 =  - 11.56405498255935;
		double a03 =  - 5.521351660657827;
		double a04 = 0.48789041615808076;
		double a10 =  - 0.5431362438346228;
		double a11 =  - 0.5240000610825333;
		double a12 = 1.0747761362453676;
		double a13 =  - 0.0014084866408688862;
		double a14 =  - 0.006231344687109832;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
		MatrixDiagonalEntries* createC6_4_Diagonals() {
double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 =  - 1.2310441501678786;
		double gamma02 =  - 7.846566219762;
		double gamma10 = 0.16123050668544858;
		double gamma12 = 0.4741493035858441;
		double gamma13 =  - 0.038978437534430796;
		double a00 =  - 2.4294528173078316;
		double a01 = 10.25691429353829;
		double a02 =  - 4.84656624284059;
		double a03 =  - 3.282188754146896;
		double a04 = 0.3012935069894299;
		double a10 =  - 0.5431362438346228;
		double a11 =  - 0.5240000610825333;
		double a12 = 1.0747761362453676;
		double a13 =  - 0.0014084866408688862;
		double a14 =  - 0.006231344687109832;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
		MatrixDiagonalEntries* createC6_5_Diagonals() {
		double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 =  - 3.531337876522152;
		double gamma02 =  - 11.2970068147929;
		double gamma10 = 0.05045368184220923;
		double gamma12 = 1.7003969127106167;
		double gamma13 = 0.3354126691761755;
		double a00 =  - 2.1419160987708987;
		double a01 = 14.474119440299228;
		double a02 =  - 8.297006814789217;
		double a03 =  - 4.4323356049301275;
		double a04 = 0.397139078188711;
		double a10 =  - 0.24136315021013707;
		double a11 =  - 1.5974102131837702;
		double a12 = 0.8455199507089511;
		double a13 = 0.9803800752434986;
		double a14 = 0.012873337440911644;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
	}
MatrixDiagonalEntries* createC6_6_Diagonals() {
double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 = 6.145631155336488;
		double gamma02 = 3.2184467330008197;
		double gamma10 = 0.05045368184220923;
		double gamma12 = 1.7003969127106167;
		double gamma13 = 0.3354126691761755;
		double a00 =  - 3.351537227752922;
		double a01 =  - 3.2669904514420853;
		double a02 = 6.218446732998853;
		double a03 = 0.4061489109990612;
		double a04 =  - 0.006067964805357227;
		double a10 =  - 0.24136315021013707;
		double a11 =  - 1.5974102131837702;
		double a12 = 0.8455199507089511;
		double a13 = 0.9803800752434986;
		double a14 = 0.012873337440911644;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* createC6_7_Diagonals() {
double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 = 6.201994599227448;
		double gamma02 = 3.3029918988489784;
		double gamma10 = 0.05045368184220923;
		double gamma12 = 1.7003969127106167;
		double gamma13 = 0.3354126691761755;
		double a00 =  - 3.3585826582465446;
		double a01 =  - 3.3703234318680804;
		double a02 = 6.302991898799598;
		double a03 = 0.4343306329296043;
		double a04 =  - 0.008416441632335094;
		double a10 =  - 0.24136315021013707;
		double a11 =  - 1.5974102131837702;
		double a12 = 0.8455199507089511;
		double a13 = 0.9803800752434986;
		double a14 = 0.012873337440911644;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* createC6_8_Diagonals() {
double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 =  - 5.709369989147757;
		double gamma02 =  - 14.564054983960053;
		double gamma10 = 0.05045368184220923;
		double gamma12 = 1.7003969127106167;
		double gamma13 = 0.3354126691761755;
		double a00 =  - 1.8696620844451162;
		double a01 = 18.467178312134738;
		double a02 =  - 11.56405498255935;
		double a03 =  - 5.521351660657827;
		double a04 = 0.48789041615808076;
		double a10 =  - 0.24136315021013707;
		double a11 =  - 1.5974102131837702;
		double a12 = 0.8455199507089511;
		double a13 = 0.9803800752434986;
		double a14 = 0.012873337440911644;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* createC6_9_Diagonals() {
	double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 =  - 1.2310441501678786;
		double gamma02 =  - 7.846566219762;
		double gamma10 = 0.05045368184220923;
		double gamma12 = 1.7003969127106167;
		double gamma13 = 0.3354126691761755;
		double a00 =  - 2.4294528173078316;
		double a01 = 10.25691429353829;
		double a02 =  - 4.84656624284059;
		double a03 =  - 3.282188754146896;
		double a04 = 0.3012935069894299;
		double a10 =  - 0.24136315021013707;
		double a11 =  - 1.5974102131837702;
		double a12 = 0.8455199507089511;
		double a13 = 0.9803800752434986;
		double a14 = 0.012873337440911644;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* createC6_10_Diagonals() {
double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 = 6.41607857818298;
		double gamma02 = 3.624117867379136;
		double gamma10 = 0.05045368184220923;
		double gamma12 = 1.7003969127106167;
		double gamma13 = 0.3354126691761755;
		double a00 =  - 3.3853431556471;
		double a01 =  - 3.762810726379067;
		double a02 = 6.624117866996977;
		double a03 = 0.541372622221082;
		double a04 =  - 0.0173366074130172;
		double a10 =  - 0.24136315021013707;
		double a11 =  - 1.5974102131837702;
		double a12 = 0.8455199507089511;
		double a13 = 0.9803800752434986;
		double a14 = 0.012873337440911644;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* createC6_11_Diagonals() {
double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 =  - 3.531337876522152;
		double gamma02 =  - 11.2970068147929;
		double gamma10 = 0.09002789833038638;
		double gamma12 = 1.5039345617386584;
		double gamma13 = 0.3627346344803884;
		double a00 =  - 2.1419160987708987;
		double a01 = 14.474119440299228;
		double a02 =  - 8.297006814789217;
		double a03 =  - 4.4323356049301275;
		double a04 = 0.397139078188711;
		double a10 =  - 0.3424581275834023;
		double a11 =  - 1.2944774639303913;
		double a12 = 0.6858143532884321;
		double a13 = 0.9249391009999962;
		double a14 = 0.026182137225974816;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* createC6_12_Diagonals() {
	double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 = 6.145631155336488;
		double gamma02 = 3.2184467330008197;
		double gamma10 = 0.09002789833038638;
		double gamma12 = 1.5039345617386584;
		double gamma13 = 0.3627346344803884;
		double a00 =  - 3.351537227752922;
		double a01 =  - 3.2669904514420853;
		double a02 = 6.218446732998853;
		double a03 = 0.4061489109990612;
		double a04 =  - 0.006067964805357227;
		double a10 =  - 0.3424581275834023;
		double a11 =  - 1.2944774639303913;
		double a12 = 0.6858143532884321;
		double a13 = 0.9249391009999962;
		double a14 = 0.026182137225974816;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* createC6_13_Diagonals() {
double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 = 6.201994599227448;
		double gamma02 = 3.3029918988489784;
		double gamma10 = 0.09002789833038638;
		double gamma12 = 1.5039345617386584;
		double gamma13 = 0.3627346344803884;
		double a00 =  - 3.3585826582465446;
		double a01 =  - 3.3703234318680804;
		double a02 = 6.302991898799598;
		double a03 = 0.4343306329296043;
		double a04 =  - 0.008416441632335094;
		double a10 =  - 0.3424581275834023;
		double a11 =  - 1.2944774639303913;
		double a12 = 0.6858143532884321;
		double a13 = 0.9249391009999962;
		double a14 = 0.026182137225974816;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* createC6_14_Diagonals() {
double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 =  - 5.709369989147757;
		double gamma02 =  - 14.564054983960053;
		double gamma10 = 0.09002789833038638;
		double gamma12 = 1.5039345617386584;
		double gamma13 = 0.3627346344803884;
		double a00 =  - 1.8696620844451162;
		double a01 = 18.467178312134738;
		double a02 =  - 11.56405498255935;
		double a03 =  - 5.521351660657827;
		double a04 = 0.48789041615808076;
		double a10 =  - 0.3424581275834023;
		double a11 =  - 1.2944774639303913;
		double a12 = 0.6858143532884321;
		double a13 = 0.9249391009999962;
		double a14 = 0.026182137225974816;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* createC6_15_Diagonals() {
double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 =  - 1.2310441501678786;
		double gamma02 =  - 7.846566219762;
		double gamma10 = 0.09002789833038638;
		double gamma12 = 1.5039345617386584;
		double gamma13 = 0.3627346344803884;
		double a00 =  - 2.4294528173078316;
		double a01 = 10.25691429353829;
		double a02 =  - 4.84656624284059;
		double a03 =  - 3.282188754146896;
		double a04 = 0.3012935069894299;
		double a10 =  - 0.3424581275834023;
		double a11 =  - 1.2944774639303913;
		double a12 = 0.6858143532884321;
		double a13 = 0.9249391009999962;
		double a14 = 0.026182137225974816;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* createC6_16_Diagonals() {
double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 = 6.41607857818298;
		double gamma02 = 3.624117867379136;
		double gamma10 = 0.09002789833038638;
		double gamma12 = 1.5039345617386584;
		double gamma13 = 0.3627346344803884;
		double a00 =  - 3.3853431556471;
		double a01 =  - 3.762810726379067;
		double a02 = 6.624117866996977;
		double a03 = 0.541372622221082;
		double a04 =  - 0.0173366074130172;
		double a10 =  - 0.3424581275834023;
		double a11 =  - 1.2944774639303913;
		double a12 = 0.6858143532884321;
		double a13 = 0.9249391009999962;
		double a14 = 0.026182137225974816;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* createUC6_1_Diagonals() {
double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 = 6.145631155336488;
		double gamma02 = 3.2184467330008197;
		double gamma10 = 0.16123050668544858;
		double gamma12 = 0.4741493035858441;
		double gamma13 =  - 0.038978437534430796;
		double a00 =  - 3.351537227752922;
		double a01 =  - 3.2669904514420853;
		double a02 = 6.218446732998853;
		double a03 = 0.4061489109990612;
		double a04 =  - 0.006067964805357227;
		double a10 =  - 0.5431362438346228;
		double a11 =  - 0.5240000610825333;
		double a12 = 1.0747761362453676;
		double a13 =  - 0.0014084866408688862;
		double a14 =  - 0.006231344687109832;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}
MatrixDiagonalEntries* createUC6_2_Diagonals() {
	double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 = 6.201994599227448;
		double gamma02 = 3.3029918988489784;
		double gamma10 = 0.26821686981382376;
		double gamma12 =  - 4.514576875444102;
		double gamma13 =  - 2.9368504377041966;
		double a00 =  - 3.3585826582465446;
		double a01 =  - 3.3703234318680804;
		double a02 = 6.302991898799598;
		double a03 = 0.4343306329296043;
		double a04 =  - 0.008416441632335094;
		double a10 =  - 0.9402623485912476;
		double a11 = 1.7808268440290136;
		double a12 = 5.100625047112881;
		double a13 =  - 5.599470788631398;
		double a14 =  - 0.34171875392618783;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}
MatrixDiagonalEntries* createUC6_3_Diagonals() {
double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 = 6.145631155336488;
		double gamma02 = 3.2184467330008197;
		double gamma10 = 0.17299738326918496;
		double gamma12 = 0.03944668586773323;
		double gamma13 =  - 0.28171267634526576;
		double a00 =  - 3.351537227752922;
		double a01 =  - 3.2669904514420853;
		double a02 = 6.218446732998853;
		double a03 = 0.4061489109990612;
		double a04 =  - 0.006067964805357227;
		double a10 =  - 0.5836479349596264;
		double a11 =  - 0.30849792900726186;
		double a12 = 1.403576864710646;
		double a13 =  - 0.47779959535023586;
		double a14 =  - 0.03363140539253506;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}
MatrixDiagonalEntries* createUC6_4_Diagonals() {
double alpha0 = 0.4963477370017426;
		double alpha = alpha0 ;

		double beta = 0.04075360091710232;
		double a1 = 0.723439643221641;
		double a2 = 0.15683084734860173;
		double gamma01 =  - 5.709369989147757;
		double gamma02 =  - 14.564054983960053;
		double gamma10 = 0.17299738326918496;
		double gamma12 = 0.03944668586773323;
		double gamma13 =  - 0.28171267634526576;
		double a00 =  - 1.8696620844451162;
		double a01 = 18.467178312134738;
		double a02 =  - 11.56405498255935;
		double a03 =  - 5.521351660657827;
		double a04 = 0.48789041615808076;
		double a10 =  - 0.5836479349596264;
		double a11 =  - 0.30849792900726186;
		double a12 = 1.403576864710646;
		double a13 =  - 0.47779959535023586;
		double a14 =  - 0.03363140539253506;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04},
			{a10, a11, a12, a13, a14}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a2, -a1, 0.0, a1, a2
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}
MatrixDiagonalEntries* createUA4_4_Diagonals() {
double alpha0 = 0.5770460201292381;
		double alpha = alpha0 ;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 10.124421930341821;
		double gamma02 = 13.061601592420779;
		double gamma10 = 0.10487483011174453;
		double gamma12 = 0.693594455285314;
		double gamma13 =  - 0.5580636171236836;
		double gamma20 = 0.02486228075248526;
		double gamma21 = 0.3686413380038593;
		double gamma23 = 0.7547612164814999;
		double gamma24 = 0.14377907331761822;
		double a00 =  - 3.6694526780300785;
		double a01 =  - 12.36997789511369;
		double a02 = 10.464968940637677;
		double a03 = 6.9873780576381375;
		double a04 =  - 1.7858829589397163;
		double a05 = 0.4303380013201043;
		double a06 =  - 0.05737146796374551;
		double a10 =  - 0.3887135485244701;
		double a11 =  - 1.0276454909901587;
		double a12 = 1.752325143103201;
		double a13 =  - 0.06782360449392447;
		double a14 =  - 0.31255502339164903;
		double a15 = 0.049383365764937896;
		double a16 =  - 0.0049708414557158255;
		double a20 =  - 0.0988179619140392;
		double a21 =  - 0.6318362848485134;
		double a22 =  - 0.33832728130509304;
		double a23 = 0.6887173470201261;
		double a24 = 0.36624370762969727;
		double a25 = 0.014714956071943472;
		double a26 =  - 0.000694482654120084;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* createUA4_5_Diagonals() {
double alpha0 = 0.5770460201292381;
		double alpha = alpha0 ;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 7.382379779647204;
		double gamma02 = 6.118391304701528;
		double gamma10 = 0.053558769421507044;
		double gamma12 = 2.843009383880429;
		double gamma13 = 1.6480384645594641;
		double gamma20 = 0.02486228075248526;
		double gamma21 = 0.3686413380038593;
		double gamma23 = 0.7547612164814999;
		double gamma24 = 0.14377907331761822;
		double a00 =  - 3.4387560411379563;
		double a01 =  - 6.120972374567166;
		double a02 = 7.819283685673539;
		double a03 = 2.0327058980606223;
		double a04 =  - 0.3578340204155545;
		double a05 = 0.07704263923889951;
		double a06 =  - 0.011469786857726549;
		double a10 =  - 0.2311615287844447;
		double a11 =  - 1.8507243442530117;
		double a12 =  - 0.7937803097614184;
		double a13 = 2.470592586730826;
		double a14 = 0.46036823621123646;
		double a15 =  - 0.061408717577990914;
		double a16 = 0.006114077338592431;
		double a20 =  - 0.0988179619140392;
		double a21 =  - 0.6318362848485134;
		double a22 =  - 0.33832728130509304;
		double a23 = 0.6887173470201261;
		double a24 = 0.36624370762969727;
		double a25 = 0.014714956071943472;
		double a26 =  - 0.000694482654120084;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* createUA4_6_Diagonals() {
double alpha0 = 0.5770460201292381;
		double alpha = alpha0 ;

		double beta = 0.08900836845092142;
		double a1 = 0.6517078440898839;
		double a2 = 0.24815882627035918;
		double a3 = 0.006009630649852392;
		double gamma01 = 9.82050086297005;
		double gamma02 = 10.282867809058313;
		double gamma10 = 0.06432504195032081;
		double gamma12 = 2.253048588922067;
		double gamma13 = 0.8947355749649457;
		double gamma20 = 0.054481322450841994;
		double gamma21 = 0.5765221339649635;
		double gamma23 = 0.44376439085350533;
		double gamma24 = 0.0505935788115157;
		double a00 =  - 3.73445251380582;
		double a01 =  - 10.765902315893966;
		double a02 = 11.158777481815811;
		double a03 = 3.8932795799881186;
		double a04 =  - 0.6389839738157034;
		double a05 = 0.09587727397420936;
		double a06 =  - 0.008595531676508965;
		double a10 =  - 0.2633689121814849;
		double a11 =  - 1.6681586712239223;
		double a12 = 0.040493403700274426;
		double a13 = 1.7567567175694963;
		double a14 = 0.14259309069789727;
		double a15 =  - 0.008532325517430831;
		double a16 = 0.00021669695996460306;
		double a20 =  - 0.2014589762066764;
		double a21 =  - 0.7601917184724901;
		double a22 = 0.1570757314505742;
		double a23 = 0.6510015139350865;
		double a24 = 0.14904467564349694;
		double a25 = 0.00495420462721734;
		double a26 =  - 0.00042543097718981916;

		// boundary elements for P matrix for 1st derivative
		std::vector<std::vector<double>> P1DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 1st derivative
		std::vector<double> P1DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 1st derivative
		std::vector<std::vector<double>> Q1DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		// diagonal elements for Q matrix for 1st derivative
		std::vector<double> Q1DiagInterior{
			-a3, -a2, -a1, 0.0, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P1DiagInterior, P1DiagBoundary, Q1DiagInterior, Q1DiagBoundary
			};
		return diagEntries;
}
MatrixDiagonalEntries* create2A_1_Diagonals() {
    		double alpha0 = 0.4917593294116515;
		double alpha = alpha0 ;

		double beta = 0.052107304747970096;
		double a1 = 0.2456096922476715;
		double a2 = 0.42112296480247163;
		double a3 = 0.017514635206853885;
		double gamma01 = 12.591315362048217;
		double gamma02 = 15.084784378502926;
		double gamma10 = 0.053356389606600524;
		double gamma12 = 2.354755322703094;
		double gamma13 = 0.6916927010503097;
		double gamma20 = 0.01459587668090503;
		double gamma21 = 0.3251836724513594;
		double gamma23 = 0.6353132625404602;
		double gamma24 = 0.09603512518086209;
		double a00 = 12.874331545332872;
		double a01 =  - 7.791236348900909;
		double a02 =  - 25.746221106082196;
		double a03 = 24.030231590355;
		double a04 =  - 4.139878085038264;
		double a05 = 0.8841382958263313;
		double a06 =  - 0.11136589149817189;
		double a10 = 0.8369729348468714;
		double a11 = 1.1485958676212564;
		double a12 =  - 4.349701163379025;
		double a13 = 1.8878205985135512;
		double a14 = 0.49399689902406285;
		double a15 =  - 0.01746788736710351;
		double a16 =  - 0.00021724928766294311;
		double a20 = 0.24876323785361718;
		double a21 = 0.6483433806079487;
		double a22 =  - 1.4133854015241178;
		double a23 =  - 0.06478123358362578;
		double a24 = 0.5309016728653824;
		double a25 = 0.051785630955101844;
		double a26 =  - 0.0016272871743160185;

		// boundary elements for P matrix for 2nd derivative
		std::vector<std::vector<double>> P2DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 2nd derivative
		std::vector<double> P2DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 2nd derivative
		std::vector<std::vector<double>> Q2DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		double t1 = -2.0 * (a1 + a2 + a3);
		// diagonal elements for Q matrix for 2nd derivative
		std::vector<double> Q2DiagInterior{
			a3, a2, a1, t1, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P2DiagInterior, P2DiagBoundary, Q2DiagInterior, Q2DiagBoundary
			};
		return diagEntries;
	}

MatrixDiagonalEntries* create2A_2_Diagonals() {
    double alpha0 = 0.4917593294116515;
		double alpha = alpha0 ;

		double beta = 0.052107304747970096;
		double a1 = 0.2456096922476715;
		double a2 = 0.42112296480247163;
		double a3 = 0.017514635206853885;
		double gamma01 = 13.09954570249808;
		double gamma02 = 16.716759470296434;
		double gamma10 = 0.053356389606600524;
		double gamma12 = 2.354755322703094;
		double gamma13 = 0.6916927010503097;
		double gamma20 = 0.01459587668090503;
		double gamma21 = 0.3251836724513594;
		double gamma23 = 0.6353132625404602;
		double gamma24 = 0.09603512518086209;
		double a00 = 13.163041777802158;
		double a01 =  - 6.2576547229806705;
		double a02 =  - 29.97782585679612;
		double a03 = 26.775476321466005;
		double a04 =  - 4.512248087768644;
		double a05 = 0.9193935875585797;
		double a06 =  - 0.11018301869699713;
		double a10 = 0.8369729348468714;
		double a11 = 1.1485958676212564;
		double a12 =  - 4.349701163379025;
		double a13 = 1.8878205985135512;
		double a14 = 0.49399689902406285;
		double a15 =  - 0.01746788736710351;
		double a16 =  - 0.00021724928766294311;
		double a20 = 0.24876323785361718;
		double a21 = 0.6483433806079487;
		double a22 =  - 1.4133854015241178;
		double a23 =  - 0.06478123358362578;
		double a24 = 0.5309016728653824;
		double a25 = 0.051785630955101844;
		double a26 =  - 0.0016272871743160185;

		// boundary elements for P matrix for 2nd derivative
		std::vector<std::vector<double>> P2DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 2nd derivative
		std::vector<double> P2DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 2nd derivative
		std::vector<std::vector<double>> Q2DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		double t1 = -2.0 * (a1 + a2 + a3);
		// diagonal elements for Q matrix for 2nd derivative
		std::vector<double> Q2DiagInterior{
			a3, a2, a1, t1, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P2DiagInterior, P2DiagBoundary, Q2DiagInterior, Q2DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* create2A_3_Diagonals() {
    double alpha0 = 0.4917593294116515;
		double alpha = alpha0 ;

		double beta = 0.052107304747970096;
		double a1 = 0.2456096922476715;
		double a2 = 0.42112296480247163;
		double a3 = 0.017514635206853885;
		double gamma01 = 12.591315362048217;
		double gamma02 = 15.084784378502926;
		double gamma10 = 0.053356389606600524;
		double gamma12 = 2.354755322703094;
		double gamma13 = 0.6916927010503097;
		double gamma20 = 0.010921427140866557;
		double gamma21 = 0.2834351283963115;
		double gamma23 = 0.7199728999288171;
		double gamma24 = 0.11937767266180463;
		double a00 = 12.874331545332872;
		double a01 =  - 7.791236348900909;
		double a02 =  - 25.746221106082196;
		double a03 = 24.030231590355;
		double a04 =  - 4.139878085038264;
		double a05 = 0.8841382958263313;
		double a06 =  - 0.11136589149817189;
		double a10 = 0.8369729348468714;
		double a11 = 1.1485958676212564;
		double a12 =  - 4.349701163379025;
		double a13 = 1.8878205985135512;
		double a14 = 0.49399689902406285;
		double a15 =  - 0.01746788736710351;
		double a16 =  - 0.00021724928766294311;
		double a20 = 0.20186732531628773;
		double a21 = 0.7305871669560142;
		double a22 =  - 1.3289567001530833;
		double a23 =  - 0.27972025346441187;
		double a24 = 0.6127265401353884;
		double a25 = 0.06539469405721846;
		double a26 =  - 0.0018987728473575086;

		// boundary elements for P matrix for 2nd derivative
		std::vector<std::vector<double>> P2DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 2nd derivative
		std::vector<double> P2DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 2nd derivative
		std::vector<std::vector<double>> Q2DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		double t1 = -2.0 * (a1 + a2 + a3);
		// diagonal elements for Q matrix for 2nd derivative
		std::vector<double> Q2DiagInterior{
			a3, a2, a1, t1, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P2DiagInterior, P2DiagBoundary, Q2DiagInterior, Q2DiagBoundary
			};
		return diagEntries;}

MatrixDiagonalEntries* create2A_4_Diagonals() {
    double alpha0 = 0.4917593294116515;
		double alpha = alpha0 ;

		double beta = 0.052107304747970096;
		double a1 = 0.2456096922476715;
		double a2 = 0.42112296480247163;
		double a3 = 0.017514635206853885;
		double gamma01 = 13.09954570249808;
		double gamma02 = 16.716759470296434;
		double gamma10 = 0.053356389606600524;
		double gamma12 = 2.354755322703094;
		double gamma13 = 0.6916927010503097;
		double gamma20 = 0.010921427140866557;
		double gamma21 = 0.2834351283963115;
		double gamma23 = 0.7199728999288171;
		double gamma24 = 0.11937767266180463;
		double a00 = 13.163041777802158;
		double a01 =  - 6.2576547229806705;
		double a02 =  - 29.97782585679612;
		double a03 = 26.775476321466005;
		double a04 =  - 4.512248087768644;
		double a05 = 0.9193935875585797;
		double a06 =  - 0.11018301869699713;
		double a10 = 0.8369729348468714;
		double a11 = 1.1485958676212564;
		double a12 =  - 4.349701163379025;
		double a13 = 1.8878205985135512;
		double a14 = 0.49399689902406285;
		double a15 =  - 0.01746788736710351;
		double a16 =  - 0.00021724928766294311;
		double a20 = 0.20186732531628773;
		double a21 = 0.7305871669560142;
		double a22 =  - 1.3289567001530833;
		double a23 =  - 0.27972025346441187;
		double a24 = 0.6127265401353884;
		double a25 = 0.06539469405721846;
		double a26 =  - 0.0018987728473575086;

		// boundary elements for P matrix for 2nd derivative
		std::vector<std::vector<double>> P2DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 2nd derivative
		std::vector<double> P2DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 2nd derivative
		std::vector<std::vector<double>> Q2DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		double t1 = -2.0 * (a1 + a2 + a3);
		// diagonal elements for Q matrix for 2nd derivative
		std::vector<double> Q2DiagInterior{
			a3, a2, a1, t1, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P2DiagInterior, P2DiagBoundary, Q2DiagInterior, Q2DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* create2A_5_Diagonals() {
    double alpha0 = 0.4917593294116515;
		double alpha = alpha0 ;

		double beta = 0.052107304747970096;
		double a1 = 0.2456096922476715;
		double a2 = 0.42112296480247163;
		double a3 = 0.017514635206853885;
		double gamma01 = 13.219555837073589;
		double gamma02 = 16.326728179232276;
		double gamma10 = 0.053356389606600524;
		double gamma12 = 2.354755322703094;
		double gamma13 = 0.6916927010503097;
		double gamma20 = 0.010921427140866557;
		double gamma21 = 0.2834351283963115;
		double gamma23 = 0.7199728999288171;
		double gamma24 = 0.11937767266180463;
		double a00 = 13.277828605682313;
		double a01 =  - 6.82136391167263;
		double a02 =  - 29.3086135591745;
		double a03 = 26.749929281684246;
		double a04 =  - 4.805612698944209;
		double a05 = 1.0357392200299127;
		double a06 =  - 0.12790716330079088;
		double a10 = 0.8369729348468714;
		double a11 = 1.1485958676212564;
		double a12 =  - 4.349701163379025;
		double a13 = 1.8878205985135512;
		double a14 = 0.49399689902406285;
		double a15 =  - 0.01746788736710351;
		double a16 =  - 0.00021724928766294311;
		double a20 = 0.20186732531628773;
		double a21 = 0.7305871669560142;
		double a22 =  - 1.3289567001530833;
		double a23 =  - 0.27972025346441187;
		double a24 = 0.6127265401353884;
		double a25 = 0.06539469405721846;
		double a26 =  - 0.0018987728473575086;

		// boundary elements for P matrix for 2nd derivative
		std::vector<std::vector<double>> P2DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 2nd derivative
		std::vector<double> P2DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 2nd derivative
		std::vector<std::vector<double>> Q2DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		double t1 = -2.0 * (a1 + a2 + a3);
		// diagonal elements for Q matrix for 2nd derivative
		std::vector<double> Q2DiagInterior{
			a3, a2, a1, t1, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P2DiagInterior, P2DiagBoundary, Q2DiagInterior, Q2DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* create2A_6_Diagonals() {
double alpha0 = 0.4917593294116515;
		double alpha = alpha0 ;

		double beta = 0.052107304747970096;
		double a1 = 0.2456096922476715;
		double a2 = 0.42112296480247163;
		double a3 = 0.017514635206853885;
		double gamma01 = 12.591315362048217;
		double gamma02 = 15.084784378502926;
		double gamma10 = 0.04577667520869812;
		double gamma12 = 2.729394168475708;
		double gamma13 = 0.8864282136850647;
		double gamma20 = 0.010921427140866557;
		double gamma21 = 0.2834351283963115;
		double gamma23 = 0.7199728999288171;
		double gamma24 = 0.11937767266180463;
		double a00 = 12.874331545332872;
		double a01 =  - 7.791236348900909;
		double a02 =  - 25.746221106082196;
		double a03 = 24.030231590355;
		double a04 =  - 4.139878085038264;
		double a05 = 0.8841382958263313;
		double a06 =  - 0.11136589149817189;
		double a10 = 0.7792149930252243;
		double a11 = 1.717844024789377;
		double a12 =  - 5.133534136228278;
		double a13 = 1.9613187453898757;
		double a14 = 0.7121824953413769;
		double a15 =  - 0.038694764010443694;
		double a16 = 0.0016686416993604049;
		double a20 = 0.20186732531628773;
		double a21 = 0.7305871669560142;
		double a22 =  - 1.3289567001530833;
		double a23 =  - 0.27972025346441187;
		double a24 = 0.6127265401353884;
		double a25 = 0.06539469405721846;
		double a26 =  - 0.0018987728473575086;

		// boundary elements for P matrix for 2nd derivative
		std::vector<std::vector<double>> P2DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 2nd derivative
		std::vector<double> P2DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 2nd derivative
		std::vector<std::vector<double>> Q2DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		double t1 = -2.0 * (a1 + a2 + a3);
		// diagonal elements for Q matrix for 2nd derivative
		std::vector<double> Q2DiagInterior{
			a3, a2, a1, t1, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P2DiagInterior, P2DiagBoundary, Q2DiagInterior, Q2DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* create2A_7_Diagonals() {
    		double alpha0 = 0.4917593294116515;
		double alpha = alpha0 ;

		double beta = 0.052107304747970096;
		double a1 = 0.2456096922476715;
		double a2 = 0.42112296480247163;
		double a3 = 0.017514635206853885;
		double gamma01 = 13.09954570249808;
		double gamma02 = 16.716759470296434;
		double gamma10 = 0.04577667520869812;
		double gamma12 = 2.729394168475708;
		double gamma13 = 0.8864282136850647;
		double gamma20 = 0.010921427140866557;
		double gamma21 = 0.2834351283963115;
		double gamma23 = 0.7199728999288171;
		double gamma24 = 0.11937767266180463;
		double a00 = 13.163041777802158;
		double a01 =  - 6.2576547229806705;
		double a02 =  - 29.97782585679612;
		double a03 = 26.775476321466005;
		double a04 =  - 4.512248087768644;
		double a05 = 0.9193935875585797;
		double a06 =  - 0.11018301869699713;
		double a10 = 0.7792149930252243;
		double a11 = 1.717844024789377;
		double a12 =  - 5.133534136228278;
		double a13 = 1.9613187453898757;
		double a14 = 0.7121824953413769;
		double a15 =  - 0.038694764010443694;
		double a16 = 0.0016686416993604049;
		double a20 = 0.20186732531628773;
		double a21 = 0.7305871669560142;
		double a22 =  - 1.3289567001530833;
		double a23 =  - 0.27972025346441187;
		double a24 = 0.6127265401353884;
		double a25 = 0.06539469405721846;
		double a26 =  - 0.0018987728473575086;

		// boundary elements for P matrix for 2nd derivative
		std::vector<std::vector<double>> P2DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 2nd derivative
		std::vector<double> P2DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 2nd derivative
		std::vector<std::vector<double>> Q2DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		double t1 = -2.0 * (a1 + a2 + a3);
		// diagonal elements for Q matrix for 2nd derivative
		std::vector<double> Q2DiagInterior{
			a3, a2, a1, t1, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P2DiagInterior, P2DiagBoundary, Q2DiagInterior, Q2DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* create2A_8_Diagonals() {
    	double alpha0 = 0.4917593294116515;
		double alpha = alpha0 ;

		double beta = 0.052107304747970096;
		double a1 = 0.2456096922476715;
		double a2 = 0.42112296480247163;
		double a3 = 0.017514635206853885;
		double gamma01 = 13.219555837073589;
		double gamma02 = 16.326728179232276;
		double gamma10 = 0.04577667520869812;
		double gamma12 = 2.729394168475708;
		double gamma13 = 0.8864282136850647;
		double gamma20 = 0.010921427140866557;
		double gamma21 = 0.2834351283963115;
		double gamma23 = 0.7199728999288171;
		double gamma24 = 0.11937767266180463;
		double a00 = 13.277828605682313;
		double a01 =  - 6.82136391167263;
		double a02 =  - 29.3086135591745;
		double a03 = 26.749929281684246;
		double a04 =  - 4.805612698944209;
		double a05 = 1.0357392200299127;
		double a06 =  - 0.12790716330079088;
		double a10 = 0.7792149930252243;
		double a11 = 1.717844024789377;
		double a12 =  - 5.133534136228278;
		double a13 = 1.9613187453898757;
		double a14 = 0.7121824953413769;
		double a15 =  - 0.038694764010443694;
		double a16 = 0.0016686416993604049;
		double a20 = 0.20186732531628773;
		double a21 = 0.7305871669560142;
		double a22 =  - 1.3289567001530833;
		double a23 =  - 0.27972025346441187;
		double a24 = 0.6127265401353884;
		double a25 = 0.06539469405721846;
		double a26 =  - 0.0018987728473575086;

		// boundary elements for P matrix for 2nd derivative
		std::vector<std::vector<double>> P2DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 2nd derivative
		std::vector<double> P2DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 2nd derivative
		std::vector<std::vector<double>> Q2DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		double t1 = -2.0 * (a1 + a2 + a3);
		// diagonal elements for Q matrix for 2nd derivative
		std::vector<double> Q2DiagInterior{
			a3, a2, a1, t1, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P2DiagInterior, P2DiagBoundary, Q2DiagInterior, Q2DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* create2A_9_Diagonals() {
    double alpha0 = 0.4917593294116515;
		double alpha = alpha0 ;

		double beta = 0.052107304747970096;
		double a1 = 0.2456096922476715;
		double a2 = 0.42112296480247163;
		double a3 = 0.017514635206853885;
		double gamma01 = 12.591315362048217;
		double gamma02 = 15.084784378502926;
		double gamma10 = 0.043543084207221326;
		double gamma12 = 2.867233528185993;
		double gamma13 = 1.059038922440833;
		double gamma20 = 0.010921427140866557;
		double gamma21 = 0.2834351283963115;
		double gamma23 = 0.7199728999288171;
		double gamma24 = 0.11937767266180463;
		double a00 = 12.874331545332872;
		double a01 =  - 7.791236348900909;
		double a02 =  - 25.746221106082196;
		double a03 = 24.030231590355;
		double a04 =  - 4.139878085038264;
		double a05 = 0.8841382958263313;
		double a06 =  - 0.11136589149817189;
		double a10 = 0.7619442805405549;
		double a11 = 1.9003588273867453;
		double a12 =  - 5.2489392905315855;
		double a13 = 1.690777127922197;
		double a14 = 0.9583674122670993;
		double a15 =  - 0.06676886636567333;
		double a16 = 0.004260508776022879;
		double a20 = 0.20186732531628773;
		double a21 = 0.7305871669560142;
		double a22 =  - 1.3289567001530833;
		double a23 =  - 0.27972025346441187;
		double a24 = 0.6127265401353884;
		double a25 = 0.06539469405721846;
		double a26 =  - 0.0018987728473575086;

		// boundary elements for P matrix for 2nd derivative
		std::vector<std::vector<double>> P2DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 2nd derivative
		std::vector<double> P2DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 2nd derivative
		std::vector<std::vector<double>> Q2DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		double t1 = -2.0 * (a1 + a2 + a3);
		// diagonal elements for Q matrix for 2nd derivative
		std::vector<double> Q2DiagInterior{
			a3, a2, a1, t1, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P2DiagInterior, P2DiagBoundary, Q2DiagInterior, Q2DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* create2A_10_Diagonals() {
    	double alpha0 = 0.4917593294116515;
		double alpha = alpha0 ;

		double beta = 0.052107304747970096;
		double a1 = 0.2456096922476715;
		double a2 = 0.42112296480247163;
		double a3 = 0.017514635206853885;
		double gamma01 = 13.09954570249808;
		double gamma02 = 16.716759470296434;
		double gamma10 = 0.043543084207221326;
		double gamma12 = 2.867233528185993;
		double gamma13 = 1.059038922440833;
		double gamma20 = 0.010921427140866557;
		double gamma21 = 0.2834351283963115;
		double gamma23 = 0.7199728999288171;
		double gamma24 = 0.11937767266180463;
		double a00 = 13.163041777802158;
		double a01 =  - 6.2576547229806705;
		double a02 =  - 29.97782585679612;
		double a03 = 26.775476321466005;
		double a04 =  - 4.512248087768644;
		double a05 = 0.9193935875585797;
		double a06 =  - 0.11018301869699713;
		double a10 = 0.7619442805405549;
		double a11 = 1.9003588273867453;
		double a12 =  - 5.2489392905315855;
		double a13 = 1.690777127922197;
		double a14 = 0.9583674122670993;
		double a15 =  - 0.06676886636567333;
		double a16 = 0.004260508776022879;
		double a20 = 0.20186732531628773;
		double a21 = 0.7305871669560142;
		double a22 =  - 1.3289567001530833;
		double a23 =  - 0.27972025346441187;
		double a24 = 0.6127265401353884;
		double a25 = 0.06539469405721846;
		double a26 =  - 0.0018987728473575086;

		// boundary elements for P matrix for 2nd derivative
		std::vector<std::vector<double>> P2DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 2nd derivative
		std::vector<double> P2DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 2nd derivative
		std::vector<std::vector<double>> Q2DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		double t1 = -2.0 * (a1 + a2 + a3);
		// diagonal elements for Q matrix for 2nd derivative
		std::vector<double> Q2DiagInterior{
			a3, a2, a1, t1, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P2DiagInterior, P2DiagBoundary, Q2DiagInterior, Q2DiagBoundary
			};
		return diagEntries;
}

MatrixDiagonalEntries* create2A_11_Diagonals() {
    double alpha0 = 0.4917593294116515;
		double alpha = alpha0 ;

		double beta = 0.052107304747970096;
		double a1 = 0.2456096922476715;
		double a2 = 0.42112296480247163;
		double a3 = 0.017514635206853885;
		double gamma01 = 13.219555837073589;
		double gamma02 = 16.326728179232276;
		double gamma10 = 0.043543084207221326;
		double gamma12 = 2.867233528185993;
		double gamma13 = 1.059038922440833;
		double gamma20 = 0.010921427140866557;
		double gamma21 = 0.2834351283963115;
		double gamma23 = 0.7199728999288171;
		double gamma24 = 0.11937767266180463;
		double a00 = 13.277828605682313;
		double a01 =  - 6.82136391167263;
		double a02 =  - 29.3086135591745;
		double a03 = 26.749929281684246;
		double a04 =  - 4.805612698944209;
		double a05 = 1.0357392200299127;
		double a06 =  - 0.12790716330079088;
		double a10 = 0.7619442805405549;
		double a11 = 1.9003588273867453;
		double a12 =  - 5.2489392905315855;
		double a13 = 1.690777127922197;
		double a14 = 0.9583674122670993;
		double a15 =  - 0.06676886636567333;
		double a16 = 0.004260508776022879;
		double a20 = 0.20186732531628773;
		double a21 = 0.7305871669560142;
		double a22 =  - 1.3289567001530833;
		double a23 =  - 0.27972025346441187;
		double a24 = 0.6127265401353884;
		double a25 = 0.06539469405721846;
		double a26 =  - 0.0018987728473575086;

		// boundary elements for P matrix for 2nd derivative
		std::vector<std::vector<double>> P2DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 2nd derivative
		std::vector<double> P2DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 2nd derivative
		std::vector<std::vector<double>> Q2DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		double t1 = -2.0 * (a1 + a2 + a3);
		// diagonal elements for Q matrix for 2nd derivative
		std::vector<double> Q2DiagInterior{
			a3, a2, a1, t1, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P2DiagInterior, P2DiagBoundary, Q2DiagInterior, Q2DiagBoundary
			};
		return diagEntries;
}
MatrixDiagonalEntries* create2A_12_Diagonals() {
    double alpha0 = 0.4917593294116515;
		double alpha = alpha0;

		double beta = 0.052107304747970096;
		double a1 = 0.2456096922476715;
		double a2 = 0.42112296480247163;
		double a3 = 0.017514635206853885;
		double gamma01 = 13.09954570249808;
		double gamma02 = 16.716759470296434;
		double gamma10 = 0.04133671573401805;
		double gamma12 = 2.9737669897152315;
		double gamma13 = 0.8498085292457918;
		double gamma20 = 0.008760842009430468;
		double gamma21 = 0.22836253132390208;
		double gamma23 = 1.1637318132072487;
		double gamma24 = 0.2883125701937544;
		double a00 = 13.163041777802158;
		double a01 =  - 6.2576547229806705;
		double a02 =  - 29.97782585679612;
		double a03 = 26.775476321466005;
		double a04 =  - 4.512248087768644;
		double a05 = 0.9193935875585797;
		double a06 =  - 0.11018301869699713;
		double a10 = 0.7414518462546776;
		double a11 = 2.108198955226382;
		double a12 =  - 5.883705167111051;
		double a13 = 2.4513957973959264;
		double a14 = 0.609188599091879;
		double a15 =  - 0.02744977558581747;
		double a16 = 0.0009197447283872701;
		double a20 = 0.1562779078792739;
		double a21 = 0.739735866846083;
		double a22 =  - 0.6454298442358054;
		double a23 =  - 1.3681669171516087;
		double a24 = 0.9247202869548631;
		double a25 = 0.20043277298276968;
		double a26 =  - 0.007570073275463454;

		// boundary elements for P matrix for 2nd derivative
		std::vector<std::vector<double>> P2DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 2nd derivative
		std::vector<double> P2DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 2nd derivative
		std::vector<std::vector<double>> Q2DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		double t1 = -2.0 * (a1 + a2 + a3);
		// diagonal elements for Q matrix for 2nd derivative
		std::vector<double> Q2DiagInterior{
			a3, a2, a1, t1, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P2DiagInterior, P2DiagBoundary, Q2DiagInterior, Q2DiagBoundary
			};
		return diagEntries;
}
MatrixDiagonalEntries* create2UA_1_Diagonals() {
		double alpha0 = 0.4917593294116515;
		double alpha = alpha0;

		double beta = 0.052107304747970096;
		double a1 = 0.2456096922476715;
		double a2 = 0.42112296480247163;
		double a3 = 0.017514635206853885;
		double gamma01 = 13.09954570249808;
		double gamma02 = 16.716759470296434;
		double gamma10 = 0.04251480550818097;
		double gamma12 = 2.9106371525253465;
		double gamma13 = 0.8212767166811402;
		double gamma20 = 0.00752359442439353;
		double gamma21 = 0.2165631224641435;
		double gamma23 = 1.234146477957571;
		double gamma24 = 0.2756878913223036;
		double a00 = 13.163041777802158;
		double a01 =  - 6.2576547229806705;
		double a02 =  - 29.97782585679612;
		double a03 = 26.775476321466005;
		double a04 =  - 4.512248087768644;
		double a05 = 0.9193935875585797;
		double a06 =  - 0.11018301869699713;
		double a10 = 0.7508115785124704;
		double a11 = 2.0131982162198447;
		double a12 =  - 5.747697585686802;
		double a13 = 2.4296155287380103;
		double a14 = 0.5776117626803633;
		double a15 =  - 0.02414032103996546;
		double a16 = 0.0006008205654979231;
		double a20 = 0.14291528608489315;
		double a21 = 0.7578358656707915;
		double a22 =  - 0.551974219821371;
		double a23 =  - 1.5809161899046533;
		double a24 = 1.0664270268282472;
		double a25 = 0.17112035047883048;
		double a26 =  - 0.0054081193369486325;

		// boundary elements for P matrix for 2nd derivative
		std::vector<std::vector<double>> P2DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 2nd derivative
		std::vector<double> P2DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 2nd derivative
		std::vector<std::vector<double>> Q2DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		double t1 = -2.0 * (a1 + a2 + a3);
		// diagonal elements for Q matrix for 2nd derivative
		std::vector<double> Q2DiagInterior{
			a3, a2, a1, t1, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P2DiagInterior, P2DiagBoundary, Q2DiagInterior, Q2DiagBoundary
			};
		return diagEntries;
	}
	MatrixDiagonalEntries* create2UA_2_Diagonals() {
		double alpha0 = 0.4917593294116515;
		double alpha = alpha0;

		double beta = 0.052107304747970096;
		double a1 = 0.2456096922476715;
		double a2 = 0.42112296480247163;
		double a3 = 0.017514635206853885;
		double gamma01 = 13.09954570249808;
		double gamma02 = 16.716759470296434;
		double gamma10 = 0.043543084207221326;
		double gamma12 = 2.867233528185993;
		double gamma13 = 1.059038922440833;
		double gamma20 = 0.008760842009430468;
		double gamma21 = 0.22836253132390208;
		double gamma23 = 1.1637318132072487;
		double gamma24 = 0.2883125701937544;
		double a00 = 13.163041777802158;
		double a01 =  - 6.2576547229806705;
		double a02 =  - 29.97782585679612;
		double a03 = 26.775476321466005;
		double a04 =  - 4.512248087768644;
		double a05 = 0.9193935875585797;
		double a06 =  - 0.11018301869699713;
		double a10 = 0.7619442805405549;
		double a11 = 1.9003588273867453;
		double a12 =  - 5.2489392905315855;
		double a13 = 1.690777127922197;
		double a14 = 0.9583674122670993;
		double a15 =  - 0.06676886636567333;
		double a16 = 0.004260508776022879;
		double a20 = 0.1562779078792739;
		double a21 = 0.739735866846083;
		double a22 =  - 0.6454298442358054;
		double a23 =  - 1.3681669171516087;
		double a24 = 0.9247202869548631;
		double a25 = 0.20043277298276968;
		double a26 =  - 0.007570073275463454;

		// boundary elements for P matrix for 2nd derivative
		std::vector<std::vector<double>> P2DiagBoundary{
			{1.0, gamma01, gamma02},
			{gamma10, 1.0, gamma12, gamma13},
			{gamma20, gamma21, 1.0, gamma23, gamma24}
		};

		// diagonal elements for P matrix for 2nd derivative
		std::vector<double> P2DiagInterior{
			beta, alpha, 1.0, alpha, beta
		};

		// boundary elements for Q matrix for 2nd derivative
		std::vector<std::vector<double>> Q2DiagBoundary{
			{a00, a01, a02, a03, a04, a05, a06},
			{a10, a11, a12, a13, a14, a15, a16},
			{a20, a21, a22, a23, a24, a25, a26}
		};

		double t1 = -2.0 * (a1 + a2 + a3);
		// diagonal elements for Q matrix for 2nd derivative
		std::vector<double> Q2DiagInterior{
			a3, a2, a1, t1, a1, a2, a3
		};

		// store the entries for matrix creation
		MatrixDiagonalEntries* diagEntries = new
			MatrixDiagonalEntries{
				P2DiagInterior, P2DiagBoundary, Q2DiagInterior, Q2DiagBoundary
			};
		return diagEntries;
	}
	
}  // namespace dendroderivs
