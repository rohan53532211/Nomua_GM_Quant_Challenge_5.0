#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <vector>
#include <iomanip>

using namespace std;

struct curve_node { // represents a point on the yield curve
  double time;
  double discount_factor;
};

struct maturity_rate { // represents the input market data for a given maturity
  double maturity;
  double deposit_rate;
  double swap_rate;
};

struct new_swap { // represents the swap for which we want to calculate the fair value
  double notional;
  double fixed_rate;
  double maturity;
  double fixed_freq;
  double float_freq;
};

class maturity_to_days { // class to convert maturity notations to days
  public:
    static double convert(const string &s) {
      int n = stoi(s.substr(0, s.size() - 1));
      char notation = s.back();
      if (notation == 'D' || notation == 'd')
        return n;
      else if (notation == 'W' || notation == 'w')
        return n * 7;
      else if (notation == 'M' || notation == 'm')
        return n * 30;
      else if (notation == 'Y' || notation == 'y')
        return n * 360;
      else
        throw runtime_error("Invalid time notation: " + s);
    }
};

class log_operation { // transform the log into the double value vice and versa
  private:
    int mode; // 0: Raw/Normal, 1: Log Space
  public:
    log_operation(int mode = 0) : mode(mode) {}

    int get_mode() const { return mode; }

    double transform(double val) const {
      if (mode == 1) {
        if (val <= 0.0) {
          throw runtime_error("Value must be positive.");
        }
        return log(val);
      }
      return val;
    }

    double inverse(double val) const {
      if (mode == 1) {
        return exp(val);
      }
      return val;
    }
};

class quadratic { // to calculate the quadratic interpolation, by using the lagrange formula
  public:
    static double lagrange_formula(double x, const vector<curve_node> &nodes) {
      if (nodes.size() < 3) {
        throw runtime_error(
            "Lagrange quadratic formula requires at least 3 nodes");
      }
      double x0 = nodes[0].time;
      double y0 = nodes[0].discount_factor;
      double x1 = nodes[1].time;
      double y1 = nodes[1].discount_factor;
      double x2 = nodes[2].time;
      double y2 = nodes[2].discount_factor;

      double L0 = ((x - x1) * (x - x2)) / ((x0 - x1) * (x0 - x2));
      double L1 = ((x - x0) * (x - x2)) / ((x1 - x0) * (x1 - x2));
      double L2 = ((x - x0) * (x - x1)) / ((x2 - x0) * (x2 - x1));

      return y0 * L0 + y1 * L1 + y2 * L2;
    }
};

class interpolator { // class for interpolation on the yield curve
  public:
    virtual double interpolate(double time, const vector<curve_node> &nodes) const = 0;

    virtual ~interpolator() = default;
};

class linear_interpolator: public interpolator { // implements linear interpolation
  private:
    log_operation transformer;

  public:
    linear_interpolator(int mode = 0) : transformer(mode) {}

    double interpolate(double time,const vector<curve_node> &nodes) const override {
      if (nodes.empty()) { // if no nodes are provided, we cannot interpolate
        throw runtime_error("No curve nodes provided for interpolation");
      }
      if (nodes.size() ==1) { // if only one node is provided, we cannot interpolate, but we can

        return nodes[0].discount_factor; // return the discount factor of that node
      }

      auto it = lower_bound(nodes.begin(), nodes.end(), time, // find the first node with time >= t
          [](const curve_node &node, double t) { return node.time < t; 
      });

      auto right = it;
      auto left = it;

      if (time <= nodes.front().time) {
        left = nodes.begin();
        right = nodes.begin() + 1;
      } else if (time >= nodes.back().time) {
        right = prev(nodes.end());
        left = prev(right);
      } else {
        right = it;
        left = prev(it);
      }

      const curve_node &node_left = *left;
      const curve_node &node_right = *right;

      double t_left = node_left.time;
      double t_right = node_right.time;
      double df_left = transformer.transform(node_left.discount_factor);
      double df_right = transformer.transform(node_right.discount_factor);

      if (t_right ==t_left) { // if the two nodes have the same time, we cannot interpolate,
        return transformer.inverse(df_left); // but we can return the discount factor of that node
      }

      double weight = (time - t_left) / (t_right - t_left);
      double linear_df = df_left + weight * (df_right - df_left);

      return transformer.inverse(linear_df);
    }
};

class average_quadratic_interpolator: public interpolator { // implements average quadratic interpolation
  private:
    log_operation transformer;

  public:
    average_quadratic_interpolator(int mode = 0) : transformer(mode) {}

    double interpolate(double time,const vector<curve_node> &nodes) const override {
      if (nodes.empty()) {
        throw runtime_error("No curve nodes provided for interpolation");
      }
      if (nodes.size() < 3) {
        throw runtime_error("At least 3 nodes are required for average quadratic interpolation");
      }

      auto it = lower_bound(nodes.begin(), nodes.end(), time,
          [](const curve_node &node, double t) { return node.time < t; 
      });

      auto right = it;
      auto left = it;

      if (time <= nodes.front().time) {
        left = nodes.begin();
        right = nodes.begin() + 1;
      } else if (time >= nodes.back().time) {
        right = prev(nodes.end());
        left = prev(right);
      } else {
        right = it;
        left = prev(it);
      }

      const curve_node &node_left = *left;
      const curve_node &node_right = *right;

      double t_left = node_left.time;
      double t_right = node_right.time;

      if (t_right == t_left) {
        return transformer.inverse(transformer.transform(node_left.discount_factor));
      }

      bool has_left_neg_1 = (left != nodes.begin());
      bool has_right_pos_1 = (right != prev(nodes.end()));

      double weight_1 = (t_right - time) / (t_right - t_left);
      double weight_2 = (time - t_left) / (t_right - t_left);

      if (has_left_neg_1 && has_right_pos_1) {
        const curve_node &node_left_neg_1 = *prev(left);
        const curve_node &node_right_pos_1 = *next(right);

        // qi nodes: right, left, left - 1
        vector<curve_node> node_qi = {node_left_neg_1, node_left, node_right};
        // qi+1 nodes: right, left, right + 1
        vector<curve_node> node_qi_1 = {node_left, node_right, node_right_pos_1};

        // change the discount factors into log space for interpolation
        for (auto &node : node_qi) {
          node.discount_factor = transformer.transform(node.discount_factor);
        }
        for (auto &node : node_qi_1) {
          node.discount_factor = transformer.transform(node.discount_factor);
        }

        double df_qi = quadratic::lagrange_formula(time, node_qi);
        double df_qi_1 = quadratic::lagrange_formula(time, node_qi_1);

        double avg_df = weight_1 * df_qi + weight_2 * df_qi_1;
        return transformer.inverse(avg_df);
      } else if (has_left_neg_1) { // if only qi is available
        const curve_node &node_left_neg_1 = *prev(left);
        vector<curve_node> node_qi = {node_left_neg_1, node_left, node_right};

        for (auto &node : node_qi) {
          node.discount_factor = transformer.transform(node.discount_factor);
        }
        double df_qi = quadratic::lagrange_formula(time, node_qi);
        return transformer.inverse(df_qi);
      } else { // if only qi+1 is available
        const curve_node &node_right_pos_1 = *next(right);
        vector<curve_node> node_qi_1 = {node_left, node_right, node_right_pos_1};

        for (auto &node : node_qi_1) {
          node.discount_factor = transformer.transform(node.discount_factor);
        }
        double df_qi_1 = quadratic::lagrange_formula(time, node_qi_1);
        return transformer.inverse(df_qi_1);
      }
    }
};

class discount_curve { // represents the discount curve costructed from the market
  private:
    vector<curve_node> nodes;
    shared_ptr<interpolator> interp;

  public:
    discount_curve(shared_ptr<interpolator> i) : interp(i) {}

    shared_ptr<interpolator> get_interpolator() const { return interp; }

    void add_node(double time, double discount_factor) {
      nodes.push_back({time, discount_factor});
    }
    double get_df(double time)
        const { // get the discount factor at a given time by interpolation
      if (time == 0.0) return 1.0;
      return interp->interpolate(time, nodes);
    }
    const vector<curve_node> &
    get_nodes() const { // get the nodes of the discount curve
      return nodes;
    }
};

class instrument {
  public:
    virtual double get_maturity() const = 0;
    virtual double get_market_quote() const = 0;
    virtual double pv(const discount_curve &curve) const = 0;
    virtual double solve_discount_factor(const discount_curve &curve) const = 0;
    virtual ~instrument() = default;
  };

// Concrete Deposit Instrument
class deposit_instrument : public instrument {
  private:
    double maturity;
    double rate;
  public:
    deposit_instrument(double maturity, double rate): maturity(maturity), rate(rate) {}

    double get_maturity() const override { return maturity; }
    double get_market_quote() const override { return rate; }

    double pv(const discount_curve &curve) const override {
      double dcf = maturity / 360.0;
      return (1.0 + rate * dcf) * curve.get_df(maturity) - 1.0;
    }

    double solve_discount_factor(const discount_curve &curve) const override {
      double dcf = maturity / 360.0;
      return 1.0 / (1.0 + rate * dcf);
    }
};

// Concrete Swap Instrument
class swap_instrument : public instrument {
  private:
    double maturity;
    double rate;
    double fixed_freq;
    double float_freq;
    double alpha;
  public:
    swap_instrument(double maturity, double rate, double fixed_freq = 180.0,double float_freq = 180.0, double alpha = 0.5)
        :maturity(maturity), rate(rate), fixed_freq(fixed_freq),float_freq(float_freq), alpha(alpha) {}

    double get_maturity() const override { return maturity; }
    double get_market_quote() const override { return rate; }

    double pv(const discount_curve &curve) const override {
      double pv_fixed = 0.0;
      double fixed_dcf = fixed_freq / 360.0;
      for (double t = fixed_freq; t <= maturity; t += fixed_freq) {
        pv_fixed += rate* fixed_dcf * curve.get_df(t);
      }
      double pv_float = 0.0;
      double float_dcf = float_freq / 360.0;
      double prev_t = 0.0;
      for (double t = float_freq; t <= maturity; t += float_freq) {
        double df_prev = curve.get_df(prev_t);
        double df_curr = curve.get_df(t);
        double forward = (df_prev / df_curr - 1.0) / float_dcf;
        pv_float += forward * float_dcf * df_curr;
        prev_t = t;
      }
      return pv_float - pv_fixed;
  }

  double solve_discount_factor(const discount_curve &curve) const override {
    if (maturity < fixed_freq) {
      double dcf = maturity/ 360.0;
      return 1.0 / (1.0 + rate* dcf);
    }
    double fixed_leg_sum = 0.0;
    for (double t = fixed_freq; t < maturity; t += fixed_freq) {
      fixed_leg_sum += alpha * curve.get_df(t);
    }
    return (1.0 - rate * fixed_leg_sum) / (1.0 + rate* alpha);
  }
};

// Generic curve bootstrapper that accepts any collection of generic instruments
class generic_bootstrapper {
public:
  static discount_curve bootstrap(const vector<shared_ptr<instrument>> &instruments,shared_ptr<interpolator> interp) {
    auto sorted_insts = instruments;
    sort(sorted_insts.begin(), sorted_insts.end(),[](const shared_ptr<instrument> &a, const shared_ptr<instrument> &b) {
       return a->get_maturity() < b->get_maturity();
    });

    discount_curve curve(interp);
    for (const auto &inst : sorted_insts) {
      if (inst->get_market_quote() <= 0.0)
        continue;
      double df = inst->solve_discount_factor(curve);
      curve.add_node(inst->get_maturity(), df);
    }
    return curve;
  }
};

class cash_bootstrapper { // calculate the deposit for cash instruments
  public:
    static discount_curve bootstrap(const vector<maturity_rate> &market_data,shared_ptr<interpolator> interp) {

      discount_curve cash_curve(interp);
      for (const auto &data : market_data) {
        if (data.deposit_rate <= 0) continue;

        double dcf = data.maturity / 360;
        double df = 1.0 / (1.0 + data.deposit_rate * dcf);

        cash_curve.add_node(data.maturity, df);
      }

      return cash_curve;
    }
};

class swap_bootstrapper { // calculate the deposit for swap isntruments
  public:
    static discount_curve bootstrap(const vector<maturity_rate> &market_data,shared_ptr<interpolator> interp) {

      vector<maturity_rate> data = market_data;
      sort(data.begin(), data.end(),[](const maturity_rate &a, const maturity_rate &b) {
       return a.maturity < b.maturity;
      });
      discount_curve swap_curve(interp);

      const double freq = 180.0; // semi-annually
      const double alpha = 0.5;  // semi-annually

      for (const auto &it : data) {
        if (it.swap_rate <= 0) continue;

        const double t = it.maturity;  // time
        const double s = it.swap_rate; // swap_rate

        double df_t = 0;

        // maturities less than 6months, the swap is essentially equal to cash rate
        if (t < freq) {
          double dcf = t / 360;
          df_t = 1 / (1 + s * dcf);
        } else { // maturities greater than 6months,
          double fixed_leg_sum = 0;
          for (double i = freq; i < t; i += freq) {
            fixed_leg_sum += alpha * swap_curve.get_df(i);
          }

          df_t = (1 - s * fixed_leg_sum) /((1 + s * alpha)); // pv(fixed) = pv(float)
        }
        swap_curve.add_node(t, df_t);
      }
      return swap_curve;
    }
};

struct swap_result { // stores the output of present value and par swap rate
  double pv;
  double par_swap_rate;
};

class swap_pricer { //
  public:
    static swap_result price(const new_swap &swap, const discount_curve &curve) {

      double pv_fixed = 0;
      double pv_float = 0;
      double denominator = 0;
      // for fixed leg
      double fixed_dcf = swap.fixed_freq / 360;
      for (double t = swap.fixed_freq; t <= swap.maturity; t += swap.fixed_freq) {
        double df_curr = curve.get_df(t);
        pv_fixed += swap.notional * swap.fixed_rate * fixed_dcf *curve.get_df(t); // calculating the pv fixed leg
        denominator += df_curr * fixed_dcf;
      }

      // for floating leg
      double float_dcf = swap.float_freq / 360;
      double prev_t = 0;
      double numerator = 0;

      for (double t = swap.float_freq; t <= swap.maturity; t += swap.float_freq) {
        double df_prev = curve.get_df(prev_t);
        double df_curr = curve.get_df(t);

        double forward_rate = (df_prev / df_curr - 1) / float_dcf;

        numerator +=forward_rate * df_curr * float_dcf; // numerator for par_swap_rate

        pv_float += swap.notional * forward_rate * float_dcf * df_curr;

        prev_t = t;
      }

      // fixed payer PV
      double pv = pv_float - pv_fixed;

      // Par swap rate
      double par_swap_rate = numerator / denominator;

      return {pv, par_swap_rate};
    }
};

struct vector_risk { // risk vectors
  vector<double> cash_linear;
  vector<double> cash_average_quadratic;
  vector<double> swap_linear;
  vector<double> swap_average_quadratic;
};

struct node_risk{
  double df;
  vector<double>senitivity;
};

class risk_vector{
  private:

    struct sens_point{double value; vector<double> grad;};      // This stores one interpolated DF value and its gradient vector
    //Find the two nodes around a given time.
    static void find_bracket (double time, const vector<curve_node> &nodes, size_t &left, size_t &right){
      if(nodes.empty()) throw runtime_error("No curve nodes available");
      if(nodes.size() == 1){
        left = right = 0;
        return;
      }
      if (time<= nodes.front().time){
        left = 0;
        right = 1;
        return;
      }
      if (time >= nodes.back().time){
        right = nodes.size()-1;
        left = right -1;
        return;
      }

      auto it = lower_bound(nodes.begin(), nodes.end(), time,[](const curve_node &node, double t){
        return node.time<t;
      });

      right = static_cast<size_t> (it - nodes.begin());
      left = right -1;
    }
    //Linear interpolation sensitivity in log 
    static sens_point linear_interp_sens(double time, const vector<curve_node> &nodes, const vector<vector<double>> &node_grads){
      const size_t n_quotes = node_grads[0].size();
      vector<double> grad (n_quotes, 0);

      if(time ==0.0) return {1,grad};
      if(nodes.size()==1) return {nodes[0].discount_factor, node_grads[0]};
      size_t li = 0, ri = 0;
      find_bracket(time, nodes, li, ri);

      const curve_node &l = nodes[li];
      const curve_node &r = nodes[ri];

      double tl = l.time;
      double tr = r.time;
      
      if(tr == tl){
        return {l.discount_factor, node_grads[li]};;
      }
      double wl = (tr - time)/(tr- tl);
      double wr = (time - tl)/(tr- tl);

      double dfl = l.discount_factor;
      double dfr = r.discount_factor;

      double log_df = wl*log(dfl) + wr*log(dfr);

      double df = exp(log_df);

      for(size_t k =0; k< n_quotes; k++){
        grad[k]= df*(wl*node_grads[li][k]/dfl + wr*node_grads[ri][k]/dfr);
      }
      return {df, grad};
    }

    // Quadratic in log, derivative of the lagrange formula

    static sens_point quadratic_log_sens(double x, const curve_node &a, const vector<double> &ga,const curve_node &b,const vector<double> &gb, const curve_node &c,const vector<double> &gc){
      
      const size_t n_quotes = ga.size();
      vector<double> grad(n_quotes, 0.0);

      double x0 = a.time;
      double x1 = b.time;
      double x2 = c.time;

      double y0 = log(a.discount_factor);
      double y1 = log(b.discount_factor);
      double y2 = log(c.discount_factor);

      double L0 = ((x - x1) * (x - x2)) / ((x0 - x1) * (x0 - x2));
      double L1 = ((x - x0) * (x - x2)) / ((x1 - x0) * (x1 - x2));
      double L2 = ((x - x0) * (x - x1)) / ((x2 - x0) * (x2 - x1));

      double q = L0 * y0 + L1 * y1 + L2 * y2;

      for (size_t k = 0; k < n_quotes; ++k) {
        grad[k] =L0 * ga[k] / a.discount_factor + L1 * gb[k] / b.discount_factor + L2 * gc[k] / c.discount_factor;
      }

      return {q, grad}; // q is log(DF)
    }

    // Average quadratic interpolation sensitivity
    static sens_point aq_interp_sens(double time, const vector<curve_node> &nodes, const vector<vector<double>> &node_grads){

      const size_t n_quotes = node_grads[0].size();
      vector<double> grad(n_quotes, 0.0);

      if(time == 0) return {1, grad};
      if(nodes.size() <3) return linear_interp_sens(time, nodes, node_grads);   // Too few nodes for quadratic leads to fall back to linear.
      
      size_t li = 0, ri = 0;
      find_bracket(time, nodes, li, ri);

      const curve_node &l = nodes[li];
      const curve_node &r = nodes[ri];

      double tl = l.time;
      double tr = r.time;

      if(tr == tl){
        return {l.discount_factor, node_grads[li]};
      }
      bool has_left_neg_1 = (li > 0);
      bool has_right_pos_1 = (ri + 1 < nodes.size());

      double w1 = (tr - time) / (tr - tl);
      double w2 = (time - tl) / (tr - tl);

       // Case 1: both quadratics exist
      if (has_left_neg_1 && has_right_pos_1) {
        const curve_node &lm1 = nodes[li - 1];
        const curve_node &rp1 = nodes[ri + 1];

        sens_point q1 = quadratic_log_sens(time,lm1, node_grads[li - 1],l,node_grads[li],r,node_grads[ri]);
        sens_point q2 = quadratic_log_sens(time,l,node_grads[li],r,node_grads[ri],rp1, node_grads[ri + 1]);

        double log_df = w1*q1.value + w2*q2.value;
        double df = exp(log_df);
        
        for (size_t k = 0; k < n_quotes; ++k) {
          grad[k] = df * (w1 * q1.grad[k] + w2 * q2.grad[k]);
        }

        return {df, grad};
      }
      else if(has_left_neg_1) {
        const curve_node &lm1 = nodes[li - 1];

        sens_point q1 = quadratic_log_sens(time,lm1, node_grads[li - 1],l,node_grads[li],r,node_grads[ri]);

        double df = exp(q1.value);

        for (size_t k = 0; k < n_quotes; ++k) {
          grad[k] = df * q1.grad[k];
        }

        return {df, grad};
      }
      else{
        const curve_node &rp1 = nodes[ri + 1];

        sens_point q2 = quadratic_log_sens(time,l,node_grads[li],r,node_grads[ri],rp1, node_grads[ri + 1]);

        double df = exp(q2.value);

        for (size_t k = 0; k < n_quotes; ++k) {
          grad[k] = df * q2.grad[k];
        }

        return {df, grad};
      }
    }

    // Build dDF(node_i) / d(c_j)
    //
    //cash bootstrap
    static vector<vector<double>> build_cash_node_grads(const vector<maturity_rate> &market_data){
      
      vector<maturity_rate> data = market_data;
      sort(data.begin(), data.end(),[](const maturity_rate &a, const maturity_rate &b) {
            return a.maturity < b.maturity;
      });
      
      const size_t n = data.size();
      vector<vector<double>> grads(n, vector<double>(n, 0.0));

      for (size_t i = 0; i < n; ++i) {
        double dcf = data[i].maturity / 360.0;
        double c = data[i].deposit_rate;

        // dDF/dc = -dcf / (1 + c*tau)^2
        grads[i][i] = -dcf / pow(1.0 + c * dcf, 2.0);
      }

      return grads;
    }

    // Build dDF(node_i) / d(p_j)
    //
    //swap bootstrap
    static vector<vector<double>> build_swap_node_grads(const vector<maturity_rate> &market_data,bool use_aq){
      
      vector<maturity_rate> data = market_data;
      sort(data.begin(), data.end(),[](const maturity_rate &a, const maturity_rate &b) {
            return a.maturity < b.maturity;
      });

      const size_t n = data.size();
      vector<curve_node> nodes;
      vector<vector<double>> grads;

      nodes.reserve(n);
      grads.reserve(n);

      const double freq = 180.0; // 6M
      const double alpha = 0.5;  

      for(size_t i=0; i<n;i++){
        const double t= data[i].maturity;
        const double s = data[i].swap_rate;
        vector<double> g(n, 0.0);
        double df = 0.0;
        if(s <= 0){
          nodes.push_back({t,0.0});
          grads.push_back(g);
          continue;
        }
        // For short maturities
        if (t < freq) {
          double dcf = t / 360.0;
          df = 1.0 / (1+s*dcf);

          // dDF/dp_i = -dcf / (1 + s*dcf)^2
          g[i] = -dcf / pow(1.0 + s * dcf, 2.0);
        }
        else{
          // A = sum(alpha * DF(t_k)) for earlier coupon dates
          double a = 0.0;

          // da/dp_j for all quotes
          vector<double> da(n, 0.0);

          for (double q = freq; q < t; q += freq) {
            // Interpolated DF at coupon date q
            // plus its gradient wrt all quotes.
            sens_point s =use_aq? aq_interp_sens(q, nodes, grads): linear_interp_sens(q, nodes, grads);
            a += alpha * s.value;

            for (size_t k = 0; k < n; ++k) {
              da[k] += alpha * s.grad[k];
            }
          }
          // Bootstrap equation:
          // df_i = (1 - s*a) / (1 + s*alpha)
          double denom = 1.0 + s * alpha;
          df = (1.0 - s * a) / denom;
          // For earlier quotes p_j: derivative comes through A
          for (size_t k = 0; k < n; ++k) {
            g[k] = -(s / denom) * da[k];
          }

          // Own quote p_i:
          // dDF/dp_i = -(a + alpha) / (1 + s*alpha)^2
          g[i] += -(a + alpha) / (denom * denom);
        }
        nodes.push_back({t, df});
        grads.push_back(g);
      }
      return grads;
    }
    
    //dPV = dPV_float - dPV_fixed
    static vector<double> pv_risk_from_node_grads(const discount_curve &curve,const new_swap &swap,const vector<vector<double>> &node_grads,bool use_aq){

      const vector<curve_node> &nodes = curve.get_nodes();
      if (nodes.empty()) throw runtime_error("Curve nodes are empty in risk engine.");

      const size_t n = node_grads[0].size();
      vector<double> risk(n, 0.0);

      double fixed_dcf = swap.fixed_freq / 360.0;
      // Sensitivity of DF at maturity T
      sens_point maturity_df =use_aq? aq_interp_sens(swap.maturity, nodes, node_grads): linear_interp_sens(swap.maturity, nodes, node_grads);

      // Floating leg sensitivity

      for (size_t k = 0; k < n; ++k) {
        risk[k] += -swap.notional * maturity_df.grad[k];
      }
      // Fixed leg sensitivity:
      for (double t = swap.fixed_freq; t <= swap.maturity + 1e-9;
        t += swap.fixed_freq) {
        sens_point s =use_aq? aq_interp_sens(t, nodes, node_grads): linear_interp_sens(t, nodes, node_grads);

        for (size_t k = 0; k < n; ++k) {
          risk[k] -= swap.notional * swap.fixed_rate * fixed_dcf * s.grad[k];
        }
      }
      return risk;
    }



  public:
    //dPV/dc_i using cash curve + linear interpolation
    static vector<double> cash_linear_risk(const vector<maturity_rate>& market_data, const new_swap &swap, const discount_curve &curve){
      vector<vector<double>> node_grads = build_cash_node_grads(market_data);
      return pv_risk_from_node_grads(curve, swap, node_grads, false);
    }

    //dPV/dc_i using cash curve + AQ interpolation
    static vector<double> cash_average_quadratic_risk(const vector<maturity_rate>& market_data, const new_swap &swap, const discount_curve &curve){
      vector<vector<double>> node_grads = build_cash_node_grads(market_data);
      return pv_risk_from_node_grads(curve, swap, node_grads, true);
    };

    //dPV/dp_i using swap curve + linear interpolation
    static vector<double> swap_linear_risk(const vector<maturity_rate>& market_data, const new_swap &swap, const discount_curve &curve){
      vector<vector<double>> node_grads = build_swap_node_grads(market_data, false);
      return pv_risk_from_node_grads(curve, swap, node_grads, false);
    };

    //dPV/dp_i using swap curve + AQ interpolation
    static vector<double> swap_average_quadratic_risk(const vector<maturity_rate>& market_data, const new_swap &swap, const discount_curve &curve){
      vector<vector<double>> node_grads = build_swap_node_grads(market_data, true);
      return pv_risk_from_node_grads(curve, swap, node_grads, true);
    };


    static vector_risk compute_all(
      const vector<maturity_rate> &market_data,
      const new_swap &swap,
      const discount_curve &cash_linear,
      const discount_curve &cash_aq,
      const discount_curve &swap_linear,
      const discount_curve &swap_aq){

        vector_risk output;

        output.cash_linear = cash_linear_risk(market_data, swap, cash_linear);
        output.cash_average_quadratic= cash_average_quadratic_risk(market_data, swap, cash_aq);
        output.swap_linear = swap_linear_risk(market_data, swap, swap_linear);
        output.swap_average_quadratic = swap_average_quadratic_risk(market_data, swap, swap_aq);

        return output;
    }
};

struct input_file { // represents the entire input data read from the file
  vector<maturity_rate> market_data;
  double query_time;
  new_swap swap;
};

class csv_reader {
private:
  static void remove_bom(string &s) {
    if (s.size() >= 3 && (unsigned char)s[0] == 0xEF &&
        (unsigned char)s[1] == 0xBB && (unsigned char)s[2] == 0xBF) {s = s.substr(3);
    }
  }

  static void trim(string &s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' ||
                          s.back() == ' ' || s.back() == '\t')) {
      s.pop_back();
    }
    size_t start = s.find_first_not_of(" \t\r\n");
    if (start != string::npos) {
      s = s.substr(start);
    }
  }

public:
  static input_file read_input(const string &filename) {
    input_file data;
    ifstream file(filename);

    if (!file.is_open()) {
      throw runtime_error("Could not open file");
    }

    string line;
    // Read n (number of market rows)
    if (!getline(file, line)) {
      throw runtime_error("Failed to read n");
    }
    remove_bom(line);
    stringstream ss(line);
    string val;
    if (!getline(ss, val, ',')) {
      throw runtime_error("Failed to parse n");
    }
    trim(val);
    int n = stoi(val);

    for (int i = 0; i < n; i++) {
      if (!getline(file, line)) {
        throw runtime_error("Failed to read market data row " + to_string(i));
      }
      stringstream row_ss(line);
      string maturity;
      string dep_str, swap_str;

      if (!getline(row_ss, maturity, ',') || !getline(row_ss, dep_str, ',') ||
          !getline(row_ss, swap_str, ',')) {
        throw runtime_error("Failed to parse market data row " + to_string(i));
      }

      trim(maturity);
      trim(dep_str);
      trim(swap_str);

      maturity_rate row;
      row.maturity = maturity_to_days::convert(maturity);
      row.deposit_rate = stod(dep_str) / 100.0;
      row.swap_rate = stod(swap_str) / 100.0;

      data.market_data.push_back(row);
    }

    // Read query time in days
    if (!getline(file, line)) {
      throw runtime_error("Failed to read query time");
    }
    stringstream q_ss(line);
    string q_val;
    if (!getline(q_ss, q_val, ',')) {
      throw runtime_error("Failed to parse query time");
    }
    trim(q_val);
    data.query_time = stod(q_val);

    data.swap.notional = 100;

    // Read swap details: fixed_rate, maturity, fixed_freq, float_freq
    if (!getline(file, line)) {
      throw runtime_error("Failed to read swap details");
    }
    stringstream swap_ss(line);
    string fixed_rate, maturity, fixed_freq, float_freq;
    if (!getline(swap_ss, fixed_rate, ',') ||
        !getline(swap_ss, maturity, ',') ||
        !getline(swap_ss, fixed_freq, ',') ||
        !getline(swap_ss, float_freq, ',')) {
      throw runtime_error("Failed to parse swap details");
    }
    trim(fixed_rate);
    trim(maturity);
    trim(fixed_freq);
    trim(float_freq);

    data.swap.fixed_rate = stod(fixed_rate) / 100.0;
    data.swap.maturity = maturity_to_days::convert(maturity);
    data.swap.fixed_freq = maturity_to_days::convert(fixed_freq);
    data.swap.float_freq = maturity_to_days::convert(float_freq);

    return data;
  }
};

void write_output_csv(
    const string& filename,
    double q1_cash_linear,
    double q1_cash_aq,
    double q1_swap_linear,
    double q1_swap_aq,
    const swap_result& cash_linear_result,
    const swap_result& cash_aq_result,
    const swap_result& swap_linear_result,
    const swap_result& swap_aq_result,
    const vector_risk& risks
){
    ofstream out(filename);
    if (!out.is_open()) {
      throw runtime_error("Could not open Output.csv for writing");
    }
    out << fixed << setprecision(8);
    // Q1: 1 row, 4 columns
    out << q1_cash_linear << ","
        << q1_cash_aq << ","
        << q1_swap_linear << ","
        << q1_swap_aq << "\n";

    // Q2.1: 2 rows, 4 columns
    // Row 1: PV
    out << cash_linear_result.pv << ","
        << cash_aq_result.pv << ","
        << swap_linear_result.pv << ","
        << swap_aq_result.pv << "\n";
    // Row 2: Par swap rate
    out << cash_linear_result.par_swap_rate << ","
        << cash_aq_result.par_swap_rate << ","
        << swap_linear_result.par_swap_rate << ","
        << swap_aq_result.par_swap_rate << "\n";
    // Q2.2: 14 rows, 4 columns
    // Each row corresponds to one market maturity, in input order.
    for (size_t i = 0; i < risks.cash_linear.size(); ++i) {
        out << risks.cash_linear[i] << ","
            << risks.cash_average_quadratic[i] << ","
            << risks.swap_linear[i] << ","
            << risks.swap_average_quadratic[i] << "\n";
    }
}

int main() {
  try {
    input_file data = csv_reader::read_input("Input.csv");

    auto linear = make_shared<linear_interpolator>(1);

    auto aq = make_shared<average_quadratic_interpolator>(1);

    discount_curve cash_linear =
        cash_bootstrapper::bootstrap(data.market_data, linear);

    discount_curve cash_aq = cash_bootstrapper::bootstrap(data.market_data, aq);

    discount_curve swap_linear =
        swap_bootstrapper::bootstrap(data.market_data, linear);

    discount_curve swap_aq = swap_bootstrapper::bootstrap(data.market_data, aq);

    swap_result cash_linear_result = swap_pricer::price(data.swap, cash_linear);

    swap_result cash_aq_result = swap_pricer::price(data.swap, cash_aq);

    swap_result swap_linear_result = swap_pricer::price(data.swap, swap_linear);

    swap_result swap_aq_result = swap_pricer::price(data.swap, swap_aq);

    vector_risk risks =risk_vector::compute_all(data.market_data,data.swap,cash_linear,cash_aq,swap_linear,swap_aq);

    write_output_csv(
        "Output.csv",
        cash_linear.get_df(data.query_time),
        cash_aq.get_df(data.query_time),
        swap_linear.get_df(data.query_time),
        swap_aq.get_df(data.query_time),
        cash_linear_result,
        cash_aq_result,
        swap_linear_result,
        swap_aq_result,
        risks
    );
    cout << fixed << setprecision(8);

    cout << "Cash Curve (Linear): " << cash_linear.get_df(data.query_time)
         << '\n';

    cout << "Cash Curve (AQ): " << cash_aq.get_df(data.query_time) << '\n';

    cout << "Swap Curve (Linear): " << swap_linear.get_df(data.query_time)
         << '\n';

    cout << "Swap Curve (AQ): " << swap_aq.get_df(data.query_time) << '\n';

    cout << "\n=========================\n";
    cout << "SWAP PRICING RESULTS\n";
    cout << "=========================\n";

    cout << "\nCash Curve + Linear\n";
    cout << "PV = " << cash_linear_result.pv << "\n";
    cout << "Par Rate = " << cash_linear_result.par_swap_rate * 100 << "%\n";
    cout << "\nCash Curve + AQ\n";
    cout << "PV = " << cash_aq_result.pv << "\n";
    cout << "Par Rate = " << cash_aq_result.par_swap_rate * 100 << "%\n";

    cout << "\nSwap Curve + Linear\n";
    cout << "PV= " << swap_linear_result.pv << "\n";
    cout << "Par Rate = " << swap_linear_result.par_swap_rate * 100 << "%\n";
    cout << "\nSwap Curve + AQ\n";
    cout << "PV= " << swap_aq_result.pv << "\n";
    cout << "Par Rate = " << swap_aq_result.par_swap_rate * 100 << "%\n";

    cout << "\n=========================\n";
    cout << "Q2.2 RISK RESULTS\n";
    cout << "=========================\n";

    cout << left<< setw(15) << "Maturity"<< setw(20) << "Cash Linear"<< setw(20) << "Cash AQ"
    << setw(20) << "Swap Linear"<< setw(20) << "Swap AQ"<< "\n";

    for(size_t i = 0;i < data.market_data.size();i++){
        cout<< setw(15)<< data.market_data[i].maturity
        << setw(20)<< risks.cash_linear[i]
        << setw(20)<< risks.cash_average_quadratic[i]
        << setw(20)<< risks.swap_linear[i]
        << setw(20)<< risks.swap_average_quadratic[i]<< "\n";
    }
  } catch (const exception &e) {
    cerr << "Error: " << e.what() << '\n';
  }

  return 0;
}