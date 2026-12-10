// Local files and joint samples only. This program does not create a ROS node.
#include <moveit/planning_scene/planning_scene.h>
#include <moveit/robot_state/conversions.h>
#include <moveit_msgs/msg/planning_scene.hpp>
#include <rclcpp/serialization.hpp>
#include <srdfdom/model.h>
#include <urdf_parser/urdf_parser.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

using Pair = std::pair<std::string, std::string>;
using Pairs = std::set<Pair>;

void print_pairs(const Pairs& pairs) {
  std::cout << "[";
  bool first = true;
  for (const auto& p : pairs) {
    if (!first) std::cout << ",";
    first = false;
    std::cout << "[" << std::quoted(p.first) << "," << std::quoted(p.second) << "]";
  }
  std::cout << "]";
}

std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

template <class T>
T cdr_file(const std::string& path) {
  const auto data = read_file(path);
  if (data.empty()) throw std::runtime_error("empty CDR file");
  rclcpp::SerializedMessage serialized(data.size());
  auto& buffer = serialized.get_rcl_serialized_message();
  std::memcpy(buffer.buffer, data.data(), data.size());
  buffer.buffer_length = data.size();
  T out;
  rclcpp::Serialization<T>().deserialize_message(&serialized, &out);
  return out;
}

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("expected scene directory");
    const std::string dir = std::string(argv[1]) + "/";
    const auto urdf = urdf::parseURDF(read_file(dir + "robot.urdf"));
    auto srdf = std::make_shared<srdf::Model>();
    if (!urdf || !srdf->initString(*urdf, read_file(dir + "robot.srdf")))
      throw std::runtime_error("unable to parse robot description");
    auto model = std::make_shared<moveit::core::RobotModel>(urdf, srdf);
    for (const auto& entry : urdf->links_) {
      const auto* link = model->getLinkModel(entry.first);
      if (!link || link->getShapes().size() != entry.second->collision_array.size())
        throw std::runtime_error("incomplete robot collision geometry: " + entry.first);
    }
    planning_scene::PlanningScene scene(model);
    using SceneMsg = moveit_msgs::msg::PlanningScene;
    const auto snapshot = cdr_file<SceneMsg>(dir + "snapshot.cdr");
    const auto diff = cdr_file<SceneMsg>(dir + "diff.cdr");
    if (snapshot.is_diff || !diff.is_diff || diff.world.collision_objects.size() != 1)
      throw std::runtime_error("expected complete snapshot plus one local obstacle object");
    scene.setPlanningSceneMsg(snapshot);
    scene.setPlanningSceneDiffMsg(diff);
    const auto& observed = diff.world.collision_objects.front();
    const auto observed_object = scene.getWorld()->getObject(observed.id);
    if (!observed_object || observed_object->shapes_.size() != observed.primitives.size() ||
        observed_object->shapes_.empty())
      throw std::runtime_error("observed collision object did not load completely");
    for (const auto& obj : snapshot.world.collision_objects) {
      if (!scene.getWorld()->hasObject(obj.id))
        throw std::runtime_error("missing world collision object: " + obj.id);
    }
    moveit::core::RobotState state(scene.getCurrentState());
    auto original = cdr_file<moveit_msgs::msg::RobotState>(dir + "start.cdr");
    moveit::core::robotStateMsgToRobotState(original, state);
    const auto* group = model->getJointModelGroup("right_arm");
    if (!group || group->getVariableCount() != 7)
      throw std::runtime_error("unexpected right arm joint group");
    // Trace all ancestors, including mimic dependencies. Only the seven
    // named independent variables in the input rows are changed below.
    std::set<std::string> inputs, moving_links;
    for (int i=1; i<=7; ++i) inputs.insert("right_arm_joint" + std::to_string(i));
    for (const auto* link : model->getLinkModels()) {
      for (auto* current = link; current;) {
        const auto* parent = current->getParentJointModel();
        if (!parent) break;
        for (const auto* driver=parent; driver; driver=driver->getMimic())
          if (inputs.count(driver->getName())) moving_links.insert(link->getName());
        current = parent->getParentLinkModel();
      }
    }
    for (const auto* name : {"right_arm_link7","right_gri_base_link","right_gri_cam_link",
                             "right_gri_l_link","right_gri_r_link"})
      if (!moving_links.count(name)) throw std::runtime_error("unverified moving tool link");
    const Pairs allowed_static{{"base_link","front_wheel_link"},{"base_link","left_wheel_link"},
                               {"base_link","right_wheel_link"},{"base_link","lift_link"}};
    state.update();
    const moveit::core::RobotState reference(state);
    Pairs existing_static;
    collision_detection::CollisionRequest req;
    req.contacts = true;
    req.max_contacts = 4096;
    req.max_contacts_per_pair = 1;

    std::string line;
    size_t idx = 0;
    while (std::getline(std::cin, line)) {
      std::istringstream row(line);
      for (int i=1; i<=7; ++i) {
        double v;
        const auto name = "right_arm_joint" + std::to_string(i);
        if (!(row >> v) || !std::isfinite(v) || !model->hasJointModel(name))
          throw std::runtime_error("invalid sample");
        state.setVariablePosition(name, v);
      }
      std::string extra;
      if (row >> extra) throw std::runtime_error("too many columns");
      state.update();
      collision_detection::CollisionResult res;
      scene.checkCollision(req, res, state);
      const bool in_bounds = state.satisfiesBounds(group, 1e-6);
      Pairs blocking;
      for (const auto& entry : res.contacts) {
        auto pair = entry.first;
        if (pair.second < pair.first) std::swap(pair.first,pair.second);
        const bool robot_links = !entry.second.empty() &&
            std::all_of(entry.second.begin(),entry.second.end(),[](const auto& c) {
              return c.body_type_1 == collision_detection::BodyType::ROBOT_LINK &&
                     c.body_type_2 == collision_detection::BodyType::ROBOT_LINK;
            });
        const auto* a = robot_links ? model->getLinkModel(pair.first) : nullptr;
        const auto* b = robot_links ? model->getLinkModel(pair.second) : nullptr;
        if (a && b && allowed_static.count(pair) && !moving_links.count(pair.first) &&
            !moving_links.count(pair.second) && (idx==0 || existing_static.count(pair))) {
          const auto relative = state.getGlobalLinkTransform(a).inverse() * state.getGlobalLinkTransform(b);
          const auto baseline = reference.getGlobalLinkTransform(a).inverse() * reference.getGlobalLinkTransform(b);
          if (relative.matrix().isApprox(baseline.matrix(),1e-10)) {
            existing_static.insert(pair);
            continue;
          }
        }
        blocking.insert(pair);
      }
      const bool complete = res.contact_count < req.max_contacts &&
                            (!res.collision || !res.contacts.empty());
      if (!blocking.empty() || !in_bounds || !complete) {
        std::cout << "CHECK {\"valid\":false,\"sample\":" << idx
                  << ",\"right_arm_in_bounds\":" << (in_bounds ? "true" : "false")
                  << ",\"complete_contacts\":" << (complete ? "true" : "false") << ",\"contacts\":";
        print_pairs(blocking);
        std::cout << ",\"static_self_contacts\":";
        print_pairs(existing_static);
        std::cout << "}\n";
        return 0;
      }
      ++idx;
    }
    if (idx == 0) throw std::runtime_error("no joint samples supplied");
    std::cout << "CHECK {\"valid\":true,\"checked\":" << idx << ",\"static_self_contacts\":";
    print_pairs(existing_static);
    std::cout << "}\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 2;
  }
}
